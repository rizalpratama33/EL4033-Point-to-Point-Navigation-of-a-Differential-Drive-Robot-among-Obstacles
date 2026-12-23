from dataclasses import asdict

from navigation.config import APFSMCConfig, RewardConfig, RobotConfig


def main():
    for config in (RobotConfig(), APFSMCConfig(), RewardConfig()):
        print(type(config).__name__)
        for name, value in asdict(config).items():
            print(f"  {name:22s} {value}")


if __name__ == "__main__":
    main()
