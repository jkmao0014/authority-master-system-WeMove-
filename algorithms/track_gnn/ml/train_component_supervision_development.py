"""P54-Z freeze / bounded TRAIN fitting / read-only completed verification."""
import argparse
import json
import component_supervision_development as experiment

if __name__=='__main__':
    p=argparse.ArgumentParser();a=p.add_mutually_exclusive_group(required=True)
    a.add_argument('--prepare-only',action='store_true');a.add_argument('--train',metavar='DIRECTORY');a.add_argument('--verify-only',metavar='DIRECTORY')
    v=p.parse_args();result=experiment.prepare() if v.prepare_only else experiment.train(v.train or v.verify_only,bool(v.verify_only))
    print(json.dumps(result,ensure_ascii=False,allow_nan=False))
