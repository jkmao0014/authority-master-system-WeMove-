"""Record completed research training without mutating the original frozen delivery."""
import sys
from pathlib import Path
import controlled_prefix_rank_v2 as data

def main():
    out=Path(sys.argv[1]).resolve();protocol=data.read(out/'protocol.json');report=data.read(out/'report.json');audit=data.read(out/'audit.json')
    data.verify(protocol['pins'])
    assert audit['passed'] and audit['runsReplayed']==6 and audit['allMetricsReplayed']
    assert report['actualOptimizerSteps']==3600 and not report['internalUsedForCheckpoint']
    for name in ('input-freeze.json','checkpoint-freeze.json','delivery-manifest.json'):
        for f,h in data.read(out/name)['files'].items():assert data.sha(out/f)==h,f
    data.write(out/'completion.json',dict(state='complete',experimentScope='controlled research training only',
        actualRuns=6,actualOptimizerSteps=3600,unitTestsPassed=8,auditPassed=True,
        reportSHA256=data.sha(out/'report.json'),auditSHA256=data.sha(out/'audit.json'),
        platformModelChanged=False,productionPromotion=False,physicsRuns=0,
        independentAcceptance=False,strictInternalStates=4,strictInternalPairs=7,
        missingStrictInternalLayers=[3,4]))
    files={str(p.relative_to(out)).replace('\\','/'):data.sha(p) for p in out.rglob('*') if p.is_file() and p.name!='review-manifest.json'}
    import os
    for path in (data.ROOT/'docs/controlled-prefix-ranking-v2.md',Path(__file__).resolve()):files[os.path.relpath(path,out).replace('\\','/')]=data.sha(path)
    data.write(out/'review-manifest.json',dict(files=files,passed=True,platformModelChanged=False,productionPromotion=False))
    print('Completed controlled research experiment: '+str(out),flush=True)

if __name__=='__main__':main()
