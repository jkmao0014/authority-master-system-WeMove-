import argparse
import json
import expanded_pair_development as experiment
if __name__=='__main__':
    parser=argparse.ArgumentParser();g=parser.add_mutually_exclusive_group(required=True)
    g.add_argument('--prepare-only',action='store_true');g.add_argument('--train',metavar='DIRECTORY');g.add_argument('--verify-only',metavar='DIRECTORY');args=parser.parse_args()
    result=experiment.prepare() if args.prepare_only else experiment.train(args.train or args.verify_only,verify_only=bool(args.verify_only))
    print(json.dumps(result,ensure_ascii=False,allow_nan=False))
