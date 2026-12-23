"""One fresh Python 3.8 process; record exact pytest phase and node order."""
import os,sys,json
from pathlib import Path
base=Path(__file__).resolve().parent
sys.path[:0]=[str(Path.cwd()),str(base/'vendor'/'pydeps')]
os.environ['PYTEST_DISABLE_PLUGIN_AUTOLOAD']='1'
import pytest
log=[]
class Capture:
    def pytest_runtest_logreport(self,report):
        log.append((report.nodeid,report.when,report.outcome,report.duration,
                    getattr(getattr(report.longrepr,'reprcrash',None),'message',str(report.longrepr))[:400] if report.failed else ''))
rc=pytest.main(['-q','--tb=no','--disable-warnings','-p','no:cacheprovider','-o','addopts=']+sys.argv[1:],plugins=[Capture()])
print('CAPTURE:'+json.dumps([int(rc),log],ensure_ascii=True),flush=True)
sys.exit(int(rc))
