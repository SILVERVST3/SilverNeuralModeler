#include <juce_audio_utils/juce_audio_utils.h>
#include "RateAdapter.h"
#include "EmbeddedModel.h"
#include <atomic>
#include <memory>

class Generated final : public juce::AudioProcessor {
public:
    static juce::AudioProcessorValueTreeState::ParameterLayout layout() {
        juce::AudioProcessorValueTreeState::ParameterLayout p;
        for(auto id:{"input","output"})
            p.add(std::make_unique<juce::AudioParameterFloat>(juce::ParameterID{id,1},
                juce::String(id).toUpperCase(),juce::NormalisableRange<float>(-24.f,24.f,.1f),0.f));
        p.add(std::make_unique<juce::AudioParameterFloat>(juce::ParameterID{"mix",1},"Mix",
                juce::NormalisableRange<float>(0.f,100.f,.1f),100.f));
        if constexpr (embedded::architecture==3||embedded::architecture==9)
            p.add(std::make_unique<juce::AudioParameterFloat>(juce::ParameterID{"control",1},"Model Control",
                juce::NormalisableRange<float>(0.f,100.f,.1f),50.f));
        if constexpr (embedded::architecture==9)
            p.add(std::make_unique<juce::AudioParameterFloat>(juce::ParameterID{"controlB",1},"Model Control B",
                juce::NormalisableRange<float>(0.f,100.f,.1f),50.f));
        p.add(std::make_unique<juce::AudioParameterBool>(juce::ParameterID{"bypass",1},"Bypass",false));
        return p;
    }
    Generated():AudioProcessor(BusesProperties().withInput("Input",juce::AudioChannelSet::stereo(),true)
            .withOutput("Output",juce::AudioChannelSet::stereo(),true)),params(*this,nullptr,"SILVER_GENERATED",layout()) {
        valid=silver::decode(embedded::bytes.data(),embedded::bytes.size(),model);
        in=params.getRawParameterValue("input");out=params.getRawParameterValue("output");
        mix=params.getRawParameterValue("mix");control=params.getRawParameterValue("control");controlB=params.getRawParameterValue("controlB");bypass=params.getRawParameterValue("bypass");
    }
    const juce::String getName() const override {return JucePlugin_Name;}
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
        auto a=l.getMainInputChannelSet();return a==l.getMainOutputChannelSet()&&
            (a==juce::AudioChannelSet::mono()||a==juce::AudioChannelSet::stereo());
    }
    void prepareToPlay(double rate,int) override {
        supported.store(config.prepare(rate)&&valid);
        for(auto& c:channels)c.reset(model);
        for(auto* s:{&ig,&og,&wet,&drive,&second})s->reset(rate,.02);
        ig.setCurrentAndTargetValue(gain(in->load()));og.setCurrentAndTargetValue(gain(out->load()));
        wet.setCurrentAndTargetValue(bypass->load()>.5f?0.f:mix->load()*.01f);
        drive.setCurrentAndTargetValue(control?control->load()*.01f:.5f);
        second.setCurrentAndTargetValue(controlB?controlB->load()*.01f:.5f);
        setLatencySamples(config.latency);
    }
    void releaseResources() override {}
    void reset() override {for(auto& c:channels)c.reset(model);}
    void processBlock(juce::AudioBuffer<float>& b,juce::MidiBuffer&) override {process(b,false);}
    void processBlockBypassed(juce::AudioBuffer<float>& b,juce::MidiBuffer&) override {process(b,true);}
    void getStateInformation(juce::MemoryBlock& dest) override {
        if(auto xml=params.copyState().createXml())copyXmlToBinary(*xml,dest);
    }
    void setStateInformation(const void* data,int size) override {
        if(size<=0||size>65536)return;
        if(auto xml=getXmlFromBinary(data,size)) {
            auto state=juce::ValueTree::fromXml(*xml);
            if(state.isValid()&&state.getType()==params.state.getType())params.replaceState(state);
        }
    }
    juce::AudioProcessorValueTreeState params;
    std::atomic<bool> supported{false};
private:
    silver::Model model;
    silver::RateConfig config;
    std::array<silver::RateChannel,2> channels{};
    bool valid=false;
    std::atomic<float>* in=nullptr,*out=nullptr,*mix=nullptr,*control=nullptr,*controlB=nullptr,*bypass=nullptr;
    juce::SmoothedValue<float> ig,og,wet,drive,second;
    static float gain(float v) noexcept {return juce::Decibels::decibelsToGain(v);}
    void process(juce::AudioBuffer<float>& b,bool hostBypass) noexcept {
        juce::ScopedNoDenormals guard;
        const int count=juce::jmin(2,getTotalNumInputChannels(),b.getNumChannels());
        for(int c=count;c<b.getNumChannels();++c)b.clear(c,0,b.getNumSamples());
        ig.setTargetValue(gain(in->load()));og.setTargetValue(gain(out->load()));
        wet.setTargetValue((hostBypass||bypass->load()>.5f)?0.f:mix->load()*.01f);
        drive.setTargetValue(control?control->load()*.01f:.5f);
        second.setTargetValue(controlB?controlB->load()*.01f:.5f);
        const bool active=supported.load();
        for(int n=0;n<b.getNumSamples();++n) {
            const float i=ig.getNextValue(),o=og.getNextValue(),m=wet.getNextValue(),d=drive.getNextValue(),cb=second.getNextValue();
            for(int c=0;c<count;++c) {
                auto f=channels[c].process(b.getSample(c,n),i,d,model,config,cb);
                float y=f.dry;
                if(active&&!hostBypass&&std::isfinite(f.wet))y=f.dry+(f.wet*o-f.dry)*m;
                b.setSample(c,n,std::isfinite(y)?y:f.dry);
            }
        }
    }
};
class Editor final: public juce::AudioProcessorEditor,private juce::Timer {
public:
    explicit Editor(Generated& p):AudioProcessorEditor(p),processor(p) {
        setSize(520,260);
        title.setText(JucePlugin_Name,juce::dontSendNotification);
        title.setFont(juce::Font(juce::FontOptions(22.f,juce::Font::bold)));
        addAndMakeVisible(title);addAndMakeVisible(status);
        const int count=embedded::architecture==9?5:embedded::architecture==3?4:3;
        for(int i=0;i<count;++i) {
            auto& s=sliders[i];auto& l=labels[i];
            s.setSliderStyle(juce::Slider::RotaryHorizontalVerticalDrag);
            s.setTextBoxStyle(juce::Slider::TextBoxBelow,false,80,22);
            s.setColour(juce::Slider::rotarySliderFillColourId,juce::Colour(0xff91c4b8));
            s.setTextValueSuffix(i<2?" dB":" %");
            l.setText(names[i],juce::dontSendNotification);l.setJustificationType(juce::Justification::centred);
            addAndMakeVisible(s);addAndMakeVisible(l);
            attachments[i]=std::make_unique<Attachment>(p.params,ids[i],s);
        }
        bypass.setButtonText("Bypass");addAndMakeVisible(bypass);
        bypassAttachment=std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment>(p.params,"bypass",bypass);
        startTimerHz(10);timerCallback();
    }
    ~Editor() override {stopTimer();}
    void paint(juce::Graphics& g) override {g.fillAll(juce::Colour(0xff20252b));}
    void resized() override {
        auto r=getLocalBounds().reduced(16);
        title.setBounds(r.removeFromTop(34));status.setBounds(r.removeFromTop(28));
        bypass.setBounds(r.removeFromBottom(25).removeFromRight(100));
        const int count=embedded::architecture==9?5:embedded::architecture==3?4:3,w=r.getWidth()/count;
        for(int i=0;i<count;++i) {auto col=r.removeFromLeft(w);labels[i].setBounds(col.removeFromTop(25));sliders[i].setBounds(col);}
    }
private:
    void timerCallback() override {
        status.setText(juce::String(embedded::experimental?"EXPERIMENTAL | ":"PREVIEW | ")+
            (processor.supported.load()?"Embedded model / 48 kHz":"DRY ONLY / unsupported rate"),juce::dontSendNotification);
    }
    using Attachment=juce::AudioProcessorValueTreeState::SliderAttachment;
    Generated& processor;
    const char* ids[5]={"input","output","mix","control","controlB"};
    const char* names[5]={"INPUT","OUTPUT","MIX","CTRL A","CTRL B"};
    juce::Label title,status;
    std::array<juce::Label,5> labels;
    std::array<juce::Slider,5> sliders;
    juce::ToggleButton bypass;
    std::array<std::unique_ptr<Attachment>,5> attachments;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment> bypassAttachment;
};
juce::AudioProcessorEditor* Generated::createEditor(){return new Editor(*this);}
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter(){return new Generated();}
