import base64
import gzip
import json

DEFAULT_PRESET = "H4sIAAAAAAAACo2VTXLbMAyF7+J1phM3nS5yg56h0wVEQhLGBMmAYB2nk7sHsheW5SHdhTbSN/h9ePr9b/dLkfe7112Nbqac0e+ezu++715HCAU/n64MRh+wlA4xQMGQknqMhfR0JfffntfcwnANSjkQShNbwqlAfhRuYSg6QeOv0PMtBDwQRg00zbqCbuIQYyCm1fefmyhFQZTiVGpeal8NY387KuRTUcE46dys+z1PQLH5mVFhSIEKCyg2sRkhWEVdZhRwWgVzL98QEH03DMURnVKKJeNaKi3MzRBdpyoahEKABe3m5ZR8TMLW6MdjekixFtvjAMJJmoKwVTJFEJywPRNQBXfwwDB1yqNIEzBat77McGiTxUac3cnZHXUniNFVHmSZnoPcGXSpl/H9xzWZHNNhrViVenu9Yuq4tDq+t7ExicNzI20mpOOyM/xrF9fJGOitks+1zCbgNuapjDSZfNnCtbGYzlUJWqd0kWnHq5xYWo95fZ/biCZkW61igKIml9hzRzMhj7JV/MvLnVUZZSEZONV1N/eeZqBdbBpHc8GmipdQ3kRy6p5ESO6QyR5BR8Um0ybhhHY2nka67+bHJvlimAPqEc3vzBfntwo3Ctv2hJzR6rRNPugqmZf352OBGKLpAby/LLuzGztQf6T+3+0DJZWD2VH3B2dO2wsCnKsidghi8yS1txEobLk/X0i2br6SBwAA"


class RunSettings:
    def __init__(self, settings):
        self.settings = settings

    def GetRunSettingFloat(self, key):
        try:
            return self.settings[key]
        except KeyError as exc:
            raise KeyError(f"Run setting {key!r} is not configured") from exc

    @classmethod
    def from_preset_str(cls, preset):
        raw = json.loads(gzip.decompress(base64.b64decode(preset)))
        return cls({entry["Item1"]: entry["Item2"] for entry in raw})

    def to_preset_str(self):
        raw = [{"Item1": key, "Item2": value} for key, value in self.settings.items()]
        encoded = json.dumps(raw, separators=(",", ":"), allow_nan=False).encode(
            "utf-8"
        )
        return base64.b64encode(gzip.compress(encoded, mtime=0)).decode("ascii")
