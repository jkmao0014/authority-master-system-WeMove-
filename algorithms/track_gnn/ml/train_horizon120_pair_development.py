"""P54-E immutable protocol and bounded training entrypoint."""
import argparse
import horizon120_pair_development as experiment
from horizon120_development import text

if __name__=='__main__':
    parser=argparse.ArgumentParser(); action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare-only',action='store_true'); action.add_argument('--train',metavar='DIRECTORY')
    action.add_argument('--verify-only',metavar='DIRECTORY'); args=parser.parse_args()
    result=experiment.prepare() if args.prepare_only else experiment.train(args.train or args.verify_only,verify_only=bool(args.verify_only))
    print(text(result),end='')
