#include <juce_audio_utils/juce_audio_utils.h>
#include <iostream>
#include <stdexcept>
#include <cmath>
#include <cstdlib>
#include <vector>
#include <string>

using namespace juce;
namespace {
constexpr int rate=48000, block=256, tail=48000;
void require(bool ok,const char* message) {if(!ok)throw std::runtime_error(message);}
File path(const char* arg) {return File::getCurrentWorkingDirectory().getChildFile(String::fromUTF8(arg));}
DynamicObject::Ptr object(){return new DynamicObject();}
void jsonFile(const File& f,const var& v) {
    require(!f.exists(),"Report already exists");
    require(f.replaceWithText(JSON::toString(v,true)),"Cannot write JSON report");
}
var describe(const PluginDescription& d,int index) {
    auto o=object();
    o->setProperty("index",index);
    o->setProperty("identifier",d.createIdentifierString());
    o->setProperty("name",d.name);
    o->setProperty("manufacturer",d.manufacturerName);
    o->setProperty("version",d.version);
    o->setProperty("instrument",d.isInstrument);
    o->setProperty("inputs",d.numInputChannels);
    o->setProperty("outputs",d.numOutputChannels);
    return var(o.get());
}
int integer(const char* s,int lo,int hi) {
    char* end=nullptr;long v=std::strtol(s,&end,10);
    require(end&&end!=s&&*end==0&&v>=lo&&v<=hi,"Invalid integer argument");
    return int(v);
}
void parameters(AudioPluginInstance& p,DynamicObject& report) {
    Array<var> rows;
    auto& params=p.getParameters();
    for(int i=0;i<params.size();++i) {
        auto* param=params[i];auto o=object();
        o->setProperty("index",i);o->setProperty("name",param->getName(128));
        o->setProperty("normalized",param->getValue());
        o->setProperty("default",param->getDefaultValue());
        o->setProperty("text",param->getCurrentValueAsText());
        o->setProperty("automatable",param->isAutomatable());
        o->setProperty("discrete",param->isDiscrete());
        rows.add(var(o.get()));
    }
    report.setProperty("parameters",rows);
}
struct Release {AudioPluginInstance& p;~Release(){p.releaseResources();}};
void render(AudioPluginInstance& p,const File& input,const File& output,DynamicObject& report) {
    require(!output.exists()&&input!=output,"Use new output file");
    AudioFormatManager formats;formats.registerBasicFormats();
    require(input.hasFileExtension("wav"),"WAV input required");
    std::unique_ptr<AudioFormatReader> reader(formats.createReaderFor(input));
    require(reader!=nullptr,"Cannot open WAV");
    require(std::abs(reader->sampleRate-rate)<.01&&reader->numChannels>=1&&reader->numChannels<=2
            &&reader->lengthInSamples>0&&reader->lengthInSamples<=rate*180LL,"Expected mono/stereo 48 kHz WAV, <=180 seconds");
    int channels=int(reader->numChannels);
    auto layout=p.getBusesLayout();
    require(layout.inputBuses.size()>0&&layout.outputBuses.size()>0,"Effect needs main input/output");
    auto set=channels==1?AudioChannelSet::mono():AudioChannelSet::stereo();
    layout.inputBuses.set(0,set);layout.outputBuses.set(0,set);
    for(int i=1;i<layout.inputBuses.size();++i)layout.inputBuses.set(i,AudioChannelSet::disabled());
    for(int i=1;i<layout.outputBuses.size();++i)layout.outputBuses.set(i,AudioChannelSet::disabled());
    require(p.setBusesLayout(layout),"Plugin rejects requested mono/stereo layout");
    p.setNonRealtime(true);p.setRateAndBufferSizeDetails(rate,block);p.prepareToPlay(rate,block);
    Release release{p};p.reset();
    const int latency=p.getLatencySamples();
    require(latency>=0&&latency<=tail,"Latency outside supported range (0–48000 samples)");
    // Preserve raw timeline and append one second of zeros; no automatic normalization.
    const int total=int(reader->lengthInSamples)+tail;
    const int bytes=total*channels*4;
    TemporaryFile temp(output);
    auto stream=temp.getFile().createOutputStream();
    require(stream&&stream->openedOk(),"Cannot open output WAV");
    auto tag=[&](const char* t){require(stream->write(t,4),"WAV write failed");};
    tag("RIFF");stream->writeInt(36+bytes+12);tag("WAVE");tag("fmt ");
    stream->writeInt(16);stream->writeShort(3);stream->writeShort(short(channels));
    stream->writeInt(rate);stream->writeInt(rate*channels*4);stream->writeShort(short(channels*4));stream->writeShort(32);
    tag("fact");stream->writeInt(4);stream->writeInt(total);tag("data");stream->writeInt(bytes);
    AudioBuffer<float> buffer(channels,block);MidiBuffer midi;
    double peak=0;
    for(int start=0;start<total;start+=block) {
        buffer.clear();midi.clear();
        const int readCount=int(jlimit<int64>(0,block,reader->lengthInSamples-start));
        if(readCount)require(reader->read(&buffer,0,readCount,start,true,true),"WAV read failed");
        for(int c=0;c<channels;++c)for(int i=0;i<block;++i)
            require(std::isfinite(buffer.getSample(c,i)),"Nonfinite input");
        p.processBlock(buffer,midi);
        require(p.getLatencySamples()==latency,"Plugin latency changed during render");
        for(int i=0;i<jmin(block,total-start);++i)for(int c=0;c<channels;++c) {
            float v=buffer.getSample(c,i);require(std::isfinite(v),"Nonfinite plugin output");
            peak=std::max(peak,std::abs(double(v)));
            require(stream->writeFloat(v),"WAV write failed");
        }
    }
    stream->flush();require(stream->getStatus().wasOk(),"WAV write failed");stream.reset();
    require(!output.exists()&&temp.overwriteTargetFileWithTemporary(),"Cannot publish WAV");
    report.setProperty("sample_rate",rate);report.setProperty("block_size",block);
    report.setProperty("latency_samples",latency);report.setProperty("input_frames",int(reader->lengthInSamples));
    report.setProperty("output_frames",total);report.setProperty("channels",channels);
    report.setProperty("peak",peak);report.setProperty("tail_frames",tail);
}
}
int runHost(int argc,char** argv) {
    try {
        ScopedJuceInitialiser_GUI init;
        require(argc>=4,"Usage: inspect BUNDLE REPORT | parameters BUNDLE REPORT INDEX | render BUNDLE REPORT INDEX INPUT OUTPUT [PARAM VALUE ...]");
        String mode(argv[1]);auto bundle=path(argv[2]);auto reportPath=path(argv[3]);
        require(bundle.hasFileExtension("vst3")&&bundle.exists(),"Select existing .vst3 file/bundle");
        require(!reportPath.exists(),"Report already exists");
        AudioPluginFormatManager manager;auto* format=new VST3PluginFormat();manager.addFormat(format);
        OwnedArray<PluginDescription> descriptions;format->findAllTypesForFile(descriptions,bundle.getFullPathName());
        require(descriptions.size()>0,"No VST3 classes found");
        auto report=object();report->setProperty("schema",1);
        if(mode=="inspect") {
            require(argc==4,"Invalid inspect arguments");
            Array<var> classes;
            for(int i=0;i<descriptions.size();++i)classes.add(describe(*descriptions[i],i));
            report->setProperty("classes",classes);
        } else {
            require(argc>=5,"Class index required");
            int index=integer(argv[4],0,descriptions.size()-1);
            auto& desc=*descriptions[index];require(!desc.isInstrument,"Only effects supported");
            String error;
            auto plugin=manager.createPluginInstance(desc,rate,block,error);
            if(!plugin)throw std::runtime_error(error.toStdString());
            report->setProperty("plugin",describe(desc,index));
            if(mode=="parameters")require(argc==5,"Invalid parameters arguments");
            else if(mode=="render") {
                require(argc>=7&&(argc-7)%2==0,"Invalid render arguments");
                require(path(argv[6])!=reportPath&&path(argv[5])!=reportPath,"Report and WAV paths must differ");
                auto& params=plugin->getParameters();
                for(int i=7;i<argc;i+=2) {
                    int k=integer(argv[i],0,params.size()-1);char* end=nullptr;float value=std::strtof(argv[i+1],&end);
                    require(end&&end!=argv[i+1]&&*end==0&&std::isfinite(value)&&value>=0&&value<=1,"Parameter value must be 0–1");
                    require(params[k]->isAutomatable(),"Parameter is not automatable");
                    params[k]->setValueNotifyingHost(value);
                }
                render(*plugin,path(argv[5]),path(argv[6]),*report);
            } else require(false,"Unknown command");
            parameters(*plugin,*report);
        }
        jsonFile(reportPath,var(report.get()));return 0;
    } catch(const std::exception& e) {std::cerr<<e.what()<<std::endl;return 1;}
}

#if JUCE_WINDOWS
int wmain(int argc,wchar_t** argv) {
    std::vector<std::string> storage;
    storage.reserve(std::size_t(argc));
    for(int i=0;i<argc;++i)storage.push_back(juce::String(argv[i]).toStdString());
    std::vector<char*> args;
    for(auto& a:storage)args.push_back(a.data());
    return runHost(argc,args.data());
}
#else
int main(int argc,char** argv) {return runHost(argc,argv);}
#endif
