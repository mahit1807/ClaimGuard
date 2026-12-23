"""Run ClaimGuard locally, from any working directory."""
import argparse,os,threading,time,urllib.request,webbrowser
from pathlib import Path

def main():
    os.chdir(Path(__file__).resolve().parent)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8000)
    parser.add_argument('--open-browser',action='store_true')
    args=parser.parse_args()
    url=f'http://127.0.0.1:{args.port}'
    if args.open_browser:
        def open_when_ready():
            for _ in range(120):
                try:
                    with urllib.request.urlopen(url+'/api/health',timeout=1) as response:
                        if response.status==200:webbrowser.open(url);return
                except OSError:time.sleep(0.5)
        threading.Thread(target=open_when_ready,daemon=True).start()
    import uvicorn
    uvicorn.run('portal.api:app',host='127.0.0.1',port=args.port)

if __name__=='__main__':main()
