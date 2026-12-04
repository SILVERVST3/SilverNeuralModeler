#include <juce_audio_utils/juce_audio_utils.h>
#include "NeuralEngine.h"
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
        p.add(std::make_unique<juce::AudioParameterBool>(juce::ParameterID{"bypass",1},"Bypass",false));
        return p;
    }
    Player():AudioProcessor(BusesProperties().withInput("Input",juce::AudioChannelSet::stereo(),true)
        .withOutput("Output",juce::AudioChannelSet::stereo(),true)),params(*this,nullptr,"SILVER",layout()) {
        inParam=params.getRawParameterValue("input");outParam=params.getRawParameterValue("output");
        mixParam=params.getRawParameterValue("mix");bypassParam=params.getRawParameterValue("bypass");
    }
    const juce::String getName() const override { return "Silver Neural Player"; }
    bool acceptsMidi() const override {return false;}
    bool producesMidi() const override {return false;}
    bool isMidiEffect() const override {return false;}
    double getTailLengthSeconds() const override {return 8.0/48000.0;}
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
        supported.store(std::abs(rate-48000.)<.01);
        for(auto& c:channels)c.reset(slots[reader]);
        input.reset(rate,.02);output.reset(rate,.02);mix.reset(rate,.02);
        input.setCurrentAndTargetValue(gain(inParam->load()));
        output.setCurrentAndTargetValue(gain(outParam->load()));
        mix.setCurrentAndTargetValue(mixParam->load()*.01f);
        setLatencySamples(0);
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
        stored=bytes;modelName=name;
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
        params.replaceState(state);
    }
    juce::AudioProcessorValueTreeState params;
    std::atomic<float> inputPeak{0},outputPeak{0};
    std::atomic<bool> supported{false};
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
    std::array<silver::Channel,2> channels{};
    std::atomic<float>* inParam=nullptr;
    std::atomic<float>* outParam=nullptr;
    std::atomic<float>* mixParam=nullptr;
    std::atomic<float>* bypassParam=nullptr;
    juce::SmoothedValue<float> input,output,mix;
    static float gain(float db) noexcept {return juce::Decibels::decibelsToGain(db);}
    void run(juce::AudioBuffer<float>& b,bool hostBypass) noexcept {
        juce::ScopedNoDenormals noDenormals;
        if(middle.load(std::memory_order_acquire)&dirty) {
            reader=middle.exchange(reader,std::memory_order_acq_rel)&mask;
            for(auto& c:channels)c.reset(slots[reader]);
        }
        auto& model=slots[reader];
        const int count=juce::jmin(2,getTotalNumInputChannels(),b.getNumChannels());
        for(int c=count;c<b.getNumChannels();++c)b.clear(c,0,b.getNumSamples());
        const bool active=supported.load()&&model.arch!=0;
        input.setTargetValue(gain(inParam->load()));
        output.setTargetValue(gain(outParam->load()));
        mix.setTargetValue((hostBypass||bypassParam->load()>.5f)?0.f:mixParam->load()*.01f);
        float pi=0.f,po=0.f;
        for(int n=0;n<b.getNumSamples();++n) {
            const float ig=input.getNextValue(),og=output.getNextValue(),wet=mix.getNextValue();
            for(int c=0;c<count;++c) {
                auto* p=b.getWritePointer(c);float x=p[n];
                if(!std::isfinite(x))x=0.f;
                float y=x;
                if(active) {
                    float v=channels[c].process(x*ig,model)*og;
                    if(std::isfinite(v)&&!hostBypass)y=x+(v-x)*wet;
                    if(!std::isfinite(y))y=x;
                }
                p[n]=y;pi=std::max(pi,std::abs(x));po=std::max(po,std::abs(y));
            }
        }
        inputPeak.store(pi,std::memory_order_relaxed);outputPeak.store(po,std::memory_order_relaxed);
    }
};

class PlayerEditor final : public juce::AudioProcessorEditor,private juce::Timer {
public:
    explicit PlayerEditor(Player& p):AudioProcessorEditor(p),processor(p) {
        setSize(570,350);
        title.setText("SILVER  /  NEURAL PLAYER",juce::dontSendNotification);
        title.setFont(juce::Font(23.f,juce::Font::bold));addAndMakeVisible(title);
        for(auto* l:{&status,&meters}) {l->setColour(juce::Label::textColourId,juce::Colour(0xffd0d8e1));addAndMakeVisible(l);}
        for(auto* s:{&input,&output,&mix}) {
            s->setSliderStyle(juce::Slider::RotaryHorizontalVerticalDrag);
            s->setTextBoxStyle(juce::Slider::TextBoxBelow,false,80,22);
            s->setColour(juce::Slider::rotarySliderFillColourId,juce::Colour(0xff91c4b8));addAndMakeVisible(s);
        }
        input.setTextValueSuffix(" dB");output.setTextValueSuffix(" dB");mix.setTextValueSuffix(" %");
        for(auto* l:{&inputLabel,&outputLabel,&mixLabel}){l->setJustificationType(juce::Justification::centred);addAndMakeVisible(l);}
        inputLabel.setText("INPUT",juce::dontSendNotification);outputLabel.setText("OUTPUT",juce::dontSendNotification);
        mixLabel.setText("MIX",juce::dontSendNotification);
        inputAttach=std::make_unique<Attachment>(p.params,"input",input);
        outputAttach=std::make_unique<Attachment>(p.params,"output",output);
        mixAttach=std::make_unique<Attachment>(p.params,"mix",mix);
        bypass.setButtonText("Bypass");addAndMakeVisible(bypass);
        bypassAttach=std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment>(p.params,"bypass",bypass);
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
                            "Only valid Silver MLP/TCN .snm files at 48 kHz are supported.");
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
        auto labels=r.removeFromTop(25);int w=labels.getWidth()/3;
        inputLabel.setBounds(labels.removeFromLeft(w));outputLabel.setBounds(labels.removeFromLeft(w));mixLabel.setBounds(labels);
        meters.setBounds(r.removeFromBottom(32));w=r.getWidth()/3;
        input.setBounds(r.removeFromLeft(w));output.setBounds(r.removeFromLeft(w));mix.setBounds(r);
    }
private:
    void timerCallback() override {
        status.setText(processor.name()+(processor.supported.load()?" | 48 kHz":" | DRY ONLY — requires 48 kHz"),juce::dontSendNotification);
        auto db=[](float x){return juce::String(juce::Decibels::gainToDecibels(x,-100.f),1);};
        meters.setText("IN "+db(processor.inputPeak.load())+" dBFS       OUT "+db(processor.outputPeak.load())+" dBFS",juce::dontSendNotification);
    }
    using Attachment=juce::AudioProcessorValueTreeState::SliderAttachment;
    Player& processor;
    juce::Label title,status,meters,inputLabel,outputLabel,mixLabel;
    juce::Slider input,output,mix;
    juce::ToggleButton bypass;
    juce::TextButton loadButton,libraryButton;
    juce::ComboBox library;
    juce::Array<juce::File> files;
    std::unique_ptr<Attachment> inputAttach,outputAttach,mixAttach;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment> bypassAttach;
    std::unique_ptr<juce::FileChooser> chooser;
};

juce::AudioProcessorEditor* Player::createEditor(){return new PlayerEditor(*this);}
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter(){return new Player();}
