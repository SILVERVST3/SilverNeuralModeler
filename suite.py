"""Single executable entry point: desktop UI and explicitly permitted worker commands."""
import sys
import argparse

def worker(name,argv):
    sys.argv=[name,*argv]
    if name=='train_audio':
        from train_audio import main
    elif name=='capture_audio':
        from capture_audio import main
    elif name=='export_model':
        from export_model import main
    elif name=='train_multi':
        from train_multi import main
    elif name=='hybrid_fit':
        from hybrid_fit import main
    elif name=='iir_fit':
        from iir_fit import main
    elif name=='fir_fit':
        from fir_fit import main
    elif name=='final_validator':
        from final_validator import main
    elif name=='project_generator':
        from project_generator import main
    elif name=='auto_refine':
        from auto_refine import main
    elif name=='auto_train':
        from auto_train import main
    elif name=='host_capture':
        from host_capture import main
    elif name=='match_audio':
        from match_audio import main
    elif name=='train_parametric':
        from train_parametric import main
    elif name=='train_dynamics':
        from train_dynamics import main
    elif name=='demo_parametric':
        from demo_parametric import generate
        p=argparse.ArgumentParser();p.add_argument('folder');p.add_argument('--seconds',type=int,default=4)
        a=p.parse_args();print(generate(a.folder,a.seconds),flush=True);return 0
    elif name=='demo_dynamics':
        from demo_dynamics import generate
        p=argparse.ArgumentParser();p.add_argument('folder');p.add_argument('--seconds',type=int,default=10)
        a=p.parse_args();print(generate(a.folder,a.seconds),flush=True);return 0
    elif name=='demo_audio':
        from demo_audio import generate
        p=argparse.ArgumentParser();p.add_argument('--output',default='demo')
        a=p.parse_args();print(generate(a.output),flush=True);return 0
    else:
        raise SystemExit('Unknown worker command.')
    main()
    return 0

def main():
    if hasattr(sys.stdout,'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8',errors='replace',line_buffering=True)
    if hasattr(sys.stderr,'reconfigure'):
        sys.stderr.reconfigure(encoding='utf-8',errors='replace',line_buffering=True)
    if len(sys.argv)>2 and sys.argv[1]=='--worker':
        return worker(sys.argv[2],sys.argv[3:])
    if sys.argv[1:]==['--smoke-test']:
        import torch, numpy, scipy, soundfile
        from PySide6.QtWidgets import QApplication
        from silver_gui import Window
        from capture_gui import CaptureDialog
        from host_gui import HostDialog
        app=QApplication([])
        w=Window();c=CaptureDialog(w)
        for i in range(c.mode.count()):c.mode.setCurrentIndex(i)
        h=HostDialog(w);h.show();app.processEvents();h.close()
        w.show();app.processEvents();w.close()
        print('Silver GUI and dependency smoke test OK',flush=True)
        return 0
    from silver_gui import main as gui
    return gui()

if __name__=='__main__':
    import multiprocessing
    multiprocessing.freeze_support()
    raise SystemExit(main())
