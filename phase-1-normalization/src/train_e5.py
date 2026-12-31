"""Run directly in VS Code to train only E5."""
if __name__ == "__main__":
    from vinorm_runtime import use_project_python
    use_project_python()
    from train import main
    main(["--method", "E5"])
