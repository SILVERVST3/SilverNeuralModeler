#include <juce_audio_utils/juce_audio_utils.h>
#include "RateAdapter.h"
#include "LevelMatch.h"
#include <atomic>
#include <mutex>
#include <memory>

class Player final : public juce::AudioProcessor {
public:
    static juce::AudioProcessorValueTreeState::ParameterLayout layout() {
        juce::AudioProcessorValueTreeState::ParameterLayout p;
        auto gain=[&](const char* id,const char* name) {
            p.add(std::make_unique<juce::AudioParameterFloat>(juce::ParameterID{id,1},name,
                juce::NormalisableRange<float>(-24.f,24.f,.1f),0.f));
        };
        gain("input","Input"); gain("output","Output");
        p.add(std::make_unique<juce::AudioParameterFloat>(juce::ParameterID{"mix",1},"Mix",
            juce::NormalisableRange<float>(0.f,100.f,.1f),100.f));
        p.add(std::make_unique<juce::AudioParameterFloat>(juce::ParameterID{"drive",1},"Neural Drive",
            juce::NormalisableRange<float>(0.f,100.f,.1f),50.f));
        p.add(std::make_unique<juce::AudioParameterBool>(juce::ParameterID{"bypass",1},"Bypass",false));
        p.add(std::make_unique<juce::AudioParameterBool>(juce::ParameterID{"dc",1},"DC Block",false));
        p.add(std::make_unique<juce::AudioParameterBool>(juce::ParameterID{"clip",1},"Wet Safety Clip",false));
        p.add(std::make_unique<juce::AudioParameterBool>(juce::ParameterID{"autoLevel",1},"Auto Level",false));
        p.add(std::make_unique<juce::AudioParameterFloat>(juce::ParameterID{"controlB",1},"Neural Control B",juce::NormalisableRange<float>(0.f,100.f,.1f),50.f));
        return p;
    }
    Player():AudioProcessor(BusesProperties().withInput("Input",juce::AudioChannelSet::stereo(),true)
        .withOutput("Output",juce::AudioChannelSet::stereo(),true)),params(*this,nullptr,"SILVER",layout()) {
        inParam=params.getRawParameterValue("input");outParam=params.getRawParameterValue("output");
        mixParam=params.getRawParameterValue("mix");bypassParam=params.getRawParameterValue("bypass");driveParam=params.getRawParameterValue("drive");secondParam=params.getRawParameterValue("controlB");
        dcParam=params.getRawParameterValue("dc");clipParam=params.getRawParameterValue("clip");
        autoLevelParam=params.getRawParameterValue("autoLevel");
    }
    const juce::String getName() const override { return "Silver Neural Player"; }
    bool acceptsMidi() const override {return false;}
    bool producesMidi() const override {return false;}
    bool isMidiEffect() const override {return false;}
    double getTailLengthSeconds() const override {return 2.0;}
    int getNumPrograms() override {return 1;}
    int getCurrentProgram() override {return 0;}
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override {return {};}
    void changeProgramName(int,const juce::String&) override {}
    bool hasEditor() const override {return true;}
    juce::AudioProcessorEditor* createEditor() override;
    juce::AudioProcessorParameter* getBypassParameter() const override {return params.getParameter("bypass");}
    bool isBusesLayoutSupported(const BusesLayout& l) const override {
        auto in=l.getMainInputChannelSet(),out=l.getMainOutputChannelSet();
        return in==out && (in==juce::AudioChannelSet::mono()||in==juce::AudioChannelSet::stereo());
    }
    void prepareToPlay(double rate,int) override {
        supported.store(rateConfig.prepare(rate));
        hostRate.store(rateConfig.valid?rateConfig.rate:0);
        for(auto& dc:dcFilters)dc.prepare(rate);
        for(auto& c:channels)c.reset(slots[reader]);
        input.reset(rate,.02);output.reset(rate,.02);mix.reset(rate,.02);drive.reset(rate,.02);second.reset(rate,.02);dcMix.reset(rate,.02);
        input.setCurrentAndTargetValue(gain(inParam->load()));
        output.setCurrentAndTargetValue(gain(outParam->load()));
        mix.setCurrentAndTargetValue(mixParam->load()*.01f);
        drive.setCurrentAndTargetValue(driveParam->load()*.01f);second.setCurrentAndTargetValue(secondParam->load()*.01f);
        dcMix.setCurrentAndTargetValue(dcParam->load()>.5f?1.f:0.f);
        levelMatcher.prepare(rate);
        autoMix.reset(rate,.05);
        autoMix.setCurrentAndTargetValue(autoLevelParam->load()>.5f?1.f:0.f);
        appliedLevel.store(1.f);
        setLatencySamples(rateConfig.latency);
    }
    void releaseResources() override {}
    void processBlock(juce::AudioBuffer<float>& b,juce::MidiBuffer&) override {run(b,false);}
    void processBlockBypassed(juce::AudioBuffer<float>& b,juce::MidiBuffer&) override {run(b,true);}
    // Only the producer side takes a mutex. Triple-buffer exchange transfers ownership:
    // reader and writer never access the same slot; middle owns the latest pending slot.
    bool publish(const juce::MemoryBlock& bytes,const juce::String& name) {
        silver::Model m;
        if(bytes.getSize()!=0&&!silver::decode(bytes.getData(),bytes.getSize(),m)) return false;
        std::lock_guard<std::mutex> guard(producer);
        slots[writer]=m;
        writer=middle.exchange(writer|dirty,std::memory_order_acq_rel)&mask;
        stored=bytes;modelName=name;parametric.store(m.arch==3||m.arch==9);dual.store(m.arch==9);
        return true;
    }
    bool load(const juce::File& file) {
        if(file.getSize()<20||file.getSize()>static_cast<juce::int64>(silver::maxBytes))return false;
        juce::MemoryBlock b;
        return file.loadFileAsData(b)&&publish(b,file.getFileName());
    }
    juce::String name() {
        std::lock_guard<std::mutex> guard(producer);return modelName;
    }
    void getStateInformation(juce::MemoryBlock& dest) override {
        auto state=params.copyState();
        {
            std::lock_guard<std::mutex> guard(producer);
            state.setProperty("modelBytes",stored.toBase64Encoding(),nullptr);
            state.setProperty("modelName",modelName,nullptr);
        }
        if(auto xml=state.createXml())copyXmlToBinary(*xml,dest);
    }
    void setStateInformation(const void* data,int size) override {
        if(size<=0||size>65536)return;
        auto xml=getXmlFromBinary(data,size);
        if(!xml)return;
        auto state=juce::ValueTree::fromXml(*xml);
        if(!state.isValid()||state.getType()!=params.state.getType())return;
        juce::MemoryBlock b;
        auto encoded=state.getProperty("modelBytes").toString();
        if(encoded.length()>12000||(!encoded.isEmpty()&&!b.fromBase64Encoding(encoded)))return;
        if(!publish(b,state.getProperty("modelName","No model").toString()))return;
        state.removeProperty("modelBytes",nullptr);state.removeProperty("modelName",nullptr);
        // Old session states do not have Drive; restore its default explicitly.
        bool hasDrive=false;
        for(int i=0;i<state.getNumChildren();++i)
            if(state.getChild(i).getProperty("id").toString()=="drive")hasDrive=true;
        if(!hasDrive) {
            auto current=params.copyState();
            for(int i=0;i<current.getNumChildren();++i) {
                auto child=current.getChild(i);
                if(child.getProperty("id").toString()=="drive") {
                    auto copy=child.createCopy();
                    copy.setProperty("value",50.f,nullptr);
                    state.addChild(copy,-1,nullptr);
                    break;
                }
            }
        }
        for(const auto* id:{"dc","clip","autoLevel","controlB"}) {
            bool found=false;
            for(int i=0;i<state.getNumChildren();++i)
                if(state.getChild(i).getProperty("id").toString()==id)found=true;
            if(!found) {
                auto current=params.copyState();
                for(int i=0;i<current.getNumChildren();++i) {
                    auto child=current.getChild(i);
                    if(child.getProperty("id").toString()==id) {
                        auto copy=child.createCopy();
                        copy.setProperty("value",juce::String(id)=="controlB"?50.f:0.f,nullptr);
                        state.addChild(copy,-1,nullptr);
                        break;
                    }
                }
            }
        }
        params.replaceState(state);
    }
    juce::AudioProcessorValueTreeState params;
    std::atomic<float> inputPeak{0},outputPeak{0},appliedLevel{1};
    std::atomic<bool> supported{false},parametric{false},dual{false};
    std::atomic<int> hostRate{0};
private:
    static_assert(std::atomic<int>::is_always_lock_free && std::atomic<float>::is_always_lock_free,
        "Player requires lock-free atomics");
    static constexpr int dirty=4,mask=3;
    std::array<silver::Model,3> slots{};
    int reader=0,writer=2;
    std::atomic<int> middle{1};
    std::mutex producer;
    juce::MemoryBlock stored;
    juce::String modelName{"No model"};
    silver::RateConfig rateConfig;
    std::array<silver::RateChannel,2> channels{};
    std::array<silver::DCBlocker,2> dcFilters{};
    std::atomic<float>* inParam=nullptr;
    std::atomic<float>* outParam=nullptr;
    std::atomic<float>* mixParam=nullptr;
    std::atomic<float>* bypassParam=nullptr;
    std::atomic<float>* driveParam=nullptr,*secondParam=nullptr;
    std::atomic<float>* dcParam=nullptr;
    std::atomic<float>* clipParam=nullptr;
    std::atomic<float>* autoLevelParam=nullptr;
    silver::LevelMatch levelMatcher;
    juce::SmoothedValue<float> input,output,mix,drive,second,dcMix,autoMix;
    static float gain(float db) noexcept {return juce::Decibels::decibelsToGain(db);}
    void run(juce::AudioBuffer<float>& b,bool hostBypass) noexcept {
        juce::ScopedNoDenormals noDenormals;
        if(middle.load(std::memory_order_acquire)&dirty) {
            reader=middle.exchange(reader,std::memory_order_acq_rel)&mask;
            for(auto& c:channels)c.changeModel(slots[reader]);
            for(auto& dc:dcFilters)dc.reset();
            levelMatcher.reset();
        }
        auto& model=slots[reader];
        const int count=juce::jmin(2,getTotalNumInputChannels(),b.getNumChannels());
        for(int c=count;c<b.getNumChannels();++c)b.clear(c,0,b.getNumSamples());
        const bool active=supported.load()&&model.arch!=0;
        input.setTargetValue(gain(inParam->load()));
        output.setTargetValue(gain(outParam->load()));
        mix.setTargetValue((hostBypass||bypassParam->load()>.5f)?0.f:mixParam->load()*.01f);
        drive.setTargetValue(driveParam->load()*.01f);second.setTargetValue(secondParam->load()*.01f);
        dcMix.setTargetValue(dcParam->load()>.5f?1.f:0.f);
        const bool clip=clipParam->load()>.5f;
        autoMix.setTargetValue(autoLevelParam->load()>.5f?1.f:0.f);
        float pi=0.f,po=0.f,lastGain=1.f;
        for(int n=0;n<b.getNumSamples();++n) {
            const float ig=input.getNextValue(),og=output.getNextValue(),wet=mix.getNextValue(),d=drive.getNextValue(),cb=second.getNextValue(),dcAmount=dcMix.getNextValue();
            std::array<float,2> dryFrames{},wetFrames{};
            float dryPower=0.f,wetPower=0.f;
            for(int c=0;c<count;++c) {
                float x=b.getSample(c,n);
                if(!std::isfinite(x))x=0.f;
                auto frame=channels[c].process(x,ig,d,model,rateConfig,cb);
                dryFrames[c]=frame.dry;
                if(active) {
                    float v=std::isfinite(frame.wet)?frame.wet:0.f;
                    const float filtered=dcFilters[c].process(v);
                    v=v+(filtered-v)*dcAmount;
                    wetFrames[c]=std::isfinite(v)?v:0.f;
                    const float dp=std::clamp(frame.dry,-32.f,32.f);
                    const float wp=std::clamp(wetFrames[c],-32.f,32.f);
                    dryPower+=dp*dp;wetPower+=wp*wp;
                }
                pi=std::max(pi,std::abs(x));
            }
            const float amount=autoMix.getNextValue();
            lastGain=active&&count>0?1.f+(levelMatcher.process(dryPower/count,wetPower/count)-1.f)*amount:1.f;
            for(int c=0;c<count;++c) {
                float y=dryFrames[c];
                if(active&&!hostBypass) {
                    float v=wetFrames[c]*lastGain*og;
                    if(clip)v=std::clamp(v,-1.f,1.f);
                    if(std::isfinite(v))y=dryFrames[c]+(v-dryFrames[c])*wet;
                    if(!std::isfinite(y))y=dryFrames[c];
                }
                b.setSample(c,n,y);po=std::max(po,std::abs(y));
            }
        }
        appliedLevel.store(lastGain,std::memory_order_relaxed);
        inputPeak.store(pi,std::memory_order_relaxed);outputPeak.store(po,std::memory_order_relaxed);
    }
};

class PlayerEditor final : public juce::AudioProcessorEditor,private juce::Timer {
public:
    explicit PlayerEditor(Player& p):AudioProcessorEditor(p),processor(p) {
        setSize(650,380);
        title.setText("SILVER  /  NEURAL PLAYER",juce::dontSendNotification);
        title.setFont(juce::Font(juce::FontOptions(23.f,juce::Font::bold)));addAndMakeVisible(title);
        for(auto* l:{&status,&meters}) {l->setColour(juce::Label::textColourId,juce::Colour(0xffd0d8e1));addAndMakeVisible(l);}
        for(auto* s:{&input,&output,&mix,&drive,&second}) {
            s->setSliderStyle(juce::Slider::RotaryHorizontalVerticalDrag);
            s->setTextBoxStyle(juce::Slider::TextBoxBelow,false,80,22);
            s->setColour(juce::Slider::rotarySliderFillColourId,juce::Colour(0xff91c4b8));addAndMakeVisible(s);
        }
        input.setTextValueSuffix(" dB");output.setTextValueSuffix(" dB");mix.setTextValueSuffix(" %");drive.setTextValueSuffix(" %");second.setTextValueSuffix(" %");
        for(auto* l:{&inputLabel,&outputLabel,&mixLabel,&driveLabel,&secondLabel}){l->setJustificationType(juce::Justification::centred);addAndMakeVisible(l);}
        inputLabel.setText("INPUT",juce::dontSendNotification);outputLabel.setText("OUTPUT",juce::dontSendNotification);
        mixLabel.setText("MIX",juce::dontSendNotification);
        driveLabel.setText("DRIVE / A",juce::dontSendNotification);secondLabel.setText("CTRL B",juce::dontSendNotification);
        secondAttach=std::make_unique<Attachment>(p.params,"controlB",second);
        driveAttach=std::make_unique<Attachment>(p.params,"drive",drive);
        inputAttach=std::make_unique<Attachment>(p.params,"input",input);
        outputAttach=std::make_unique<Attachment>(p.params,"output",output);
        mixAttach=std::make_unique<Attachment>(p.params,"mix",mix);
        bypass.setButtonText("Bypass");addAndMakeVisible(bypass);
        bypassAttach=std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment>(p.params,"bypass",bypass);
        dcToggle.setButtonText("DC Block");clipToggle.setButtonText("Wet Safety Clip");
        addAndMakeVisible(dcToggle);addAndMakeVisible(clipToggle);
        autoToggle.setButtonText("Auto Level");addAndMakeVisible(autoToggle);
        autoAttach=std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment>(p.params,"autoLevel",autoToggle);
        dcAttach=std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment>(p.params,"dc",dcToggle);
        clipAttach=std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment>(p.params,"clip",clipToggle);
        loadButton.setButtonText("LOAD MODEL (.snm)");addAndMakeVisible(loadButton);
        loadButton.onClick=[this] {
            chooser=std::make_unique<juce::FileChooser>("Select Silver neural model",juce::File{},"*.snm");
            auto safe=juce::Component::SafePointer<PlayerEditor>(this);
            chooser->launchAsync(juce::FileBrowserComponent::openMode|juce::FileBrowserComponent::canSelectFiles,
                [safe](const juce::FileChooser& fc) {
                    if(safe==nullptr)return;
                    auto file=fc.getResult();
                    if(file.existsAsFile()&&!safe->processor.load(file))
                        juce::AlertWindow::showMessageBoxAsync(juce::AlertWindow::WarningIcon,"Invalid model",
                            "Only valid Silver MLP/TCN/Drive/LSTM/GRU/FIR/IIR/MLP+FIR/Dual MLP .snm files at 48 kHz are supported.");
                });
        };
        libraryButton.setButtonText("LIBRARY");
        addAndMakeVisible(libraryButton);
        addAndMakeVisible(library);
        library.setTextWhenNothingSelected("Choose a model folder");
        libraryButton.onClick=[this] {
            chooser=std::make_unique<juce::FileChooser>("Select model library folder");
            auto safe=juce::Component::SafePointer<PlayerEditor>(this);
            chooser->launchAsync(juce::FileBrowserComponent::openMode|juce::FileBrowserComponent::canSelectDirectories,
                [safe](const juce::FileChooser& fc) {
                    if(safe==nullptr)return;
                    auto folder=fc.getResult();
                    if(!folder.isDirectory())return;
                    safe->library.clear(juce::dontSendNotification);
                    safe->files.clear();
                    auto found=folder.findChildFiles(juce::File::findFiles,false,"*.snm");
                    for(const auto& file:found) {
                        if(safe->files.size()>=512)break;
                        if(file.getSize()<20||file.getSize()>static_cast<juce::int64>(silver::maxBytes))continue;
                        safe->files.add(file);
                        safe->library.addItem(file.getFileNameWithoutExtension(),safe->files.size());
                    }
                    safe->library.setTextWhenNothingSelected(safe->files.isEmpty()?"No .snm models":"Select model");
                });
        };
        library.onChange=[this] {
            const int i=library.getSelectedId()-1;
            if(i>=0&&i<files.size()&&!processor.load(files[i])) {
                library.setSelectedId(0,juce::dontSendNotification);
                juce::AlertWindow::showMessageBoxAsync(juce::AlertWindow::WarningIcon,"Invalid model","The current model was preserved.");
            }
        };
        startTimerHz(15);timerCallback();
    }
    ~PlayerEditor() override {stopTimer();}
    void paint(juce::Graphics& g) override {
        g.fillAll(juce::Colour(0xff20252b));g.setColour(juce::Colour(0xff414b56));
        g.drawRoundedRectangle(getLocalBounds().toFloat().reduced(8),8.f,1.f);
    }
    void resized() override {
        auto r=getLocalBounds().reduced(18);
        title.setBounds(r.removeFromTop(32));status.setBounds(r.removeFromTop(25));
        auto bar=r.removeFromTop(35);loadButton.setBounds(bar.removeFromLeft(225));bypass.setBounds(bar.removeFromRight(100));
        auto lib=r.removeFromTop(35);libraryButton.setBounds(lib.removeFromLeft(100));lib.removeFromLeft(8);library.setBounds(lib);
        auto protection=r.removeFromTop(28);dcToggle.setBounds(protection.removeFromLeft(125));clipToggle.setBounds(protection.removeFromLeft(180));autoToggle.setBounds(protection.removeFromLeft(140));
        auto labels=r.removeFromTop(25);int w=labels.getWidth()/5;
        inputLabel.setBounds(labels.removeFromLeft(w));outputLabel.setBounds(labels.removeFromLeft(w));mixLabel.setBounds(labels.removeFromLeft(w));driveLabel.setBounds(labels.removeFromLeft(w));secondLabel.setBounds(labels);
        meters.setBounds(r.removeFromBottom(32));w=r.getWidth()/5;
        input.setBounds(r.removeFromLeft(w));output.setBounds(r.removeFromLeft(w));mix.setBounds(r.removeFromLeft(w));drive.setBounds(r.removeFromLeft(w));second.setBounds(r);
    }
private:
    void timerCallback() override {
        status.setText(processor.name()+(processor.supported.load()?(" | "+juce::String(processor.hostRate.load()/1000.0,1)+" kHz / model 48 kHz"):" | DRY ONLY — unsupported sample rate"),juce::dontSendNotification);
        drive.setEnabled(processor.parametric.load());second.setEnabled(processor.dual.load());
        auto db=[](float x){return juce::String(juce::Decibels::gainToDecibels(x,-100.f),1);};
        meters.setText("IN "+db(processor.inputPeak.load())+" dBFS       OUT "+db(processor.outputPeak.load())+" dBFS       LEVEL "+db(processor.appliedLevel.load())+" dB",juce::dontSendNotification);
    }
    using Attachment=juce::AudioProcessorValueTreeState::SliderAttachment;
    Player& processor;
    juce::Label title,status,meters,inputLabel,outputLabel,mixLabel,driveLabel,secondLabel;
    juce::Slider input,output,mix,drive,second;
    juce::ToggleButton bypass,dcToggle,clipToggle,autoToggle;
    juce::TextButton loadButton,libraryButton;
    juce::ComboBox library;
    juce::Array<juce::File> files;
    std::unique_ptr<Attachment> inputAttach,outputAttach,mixAttach,driveAttach,secondAttach;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment> bypassAttach,dcAttach,clipAttach,autoAttach;
    std::unique_ptr<juce::FileChooser> chooser;
};

juce::AudioProcessorEditor* Player::createEditor(){return new PlayerEditor(*this);}
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter(){return new Player();}
