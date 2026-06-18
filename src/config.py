from pydantic_settings  import Basesettings

class settings(Basesettings):
    app_name: str  = "multi-agent ml ops"
    app_version: str = "1.0.0"

    class config:
        env_file = ".env"

settings = settings()
