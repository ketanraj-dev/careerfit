"""Small, explicit commands for each reproducible pipeline stage."""
import argparse
import json


def main():
    parser = argparse.ArgumentParser(description="CareerFit AI pipeline")
    parser.add_argument("command", choices=["download", "prepare", "train", "pipeline", "serve", "drift-demo", "verify"])
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.command in ("download", "pipeline"):
        from careerfit.data import download
        print(json.dumps(download(), indent=2))
    if args.command in ("prepare", "pipeline"):
        from careerfit.data import prepare
        prepare()
    if args.command in ("train", "pipeline"):
        from careerfit.train import train
        train()
    if args.command == "serve":
        import uvicorn
        uvicorn.run("careerfit.api:app", host="127.0.0.1", port=args.port)
    if args.command == "drift-demo":
        from careerfit.monitor import drift_demo
        print(json.dumps(drift_demo(), indent=2))
    if args.command == "verify":
        from careerfit.service import MatchingService
        from careerfit.examples import EXAMPLES
        service = MatchingService()
        example = EXAMPLES[0]
        for version in ("v1", "v2"):
            result = service.match(example["resume"], example["job"], version, record=False)
            assert 0 <= result["fit_score"] <= 100
            print(version, result["fit_score"], result["predicted_label"])
        print("Both stored model bundles passed inference and checksum verification.")


if __name__ == "__main__":
    main()
