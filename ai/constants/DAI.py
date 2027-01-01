"""Inventory for AI tools and the private inference accounting service."""


class DAI:
    VERSION = "0.2.0"
    CMDB_TYPE = "application"
    CMDB_SUBTYPE = "Local AI mini-apps"
    CMDB_SUPPLIER = "Nadim-Daniel"
    CMDB_CODENAME = "Canopus"
    BASE_DIR = "/opt/prod/ai"
    CMDB_COMPONENTS = ()
    CMDB_DATABASES = ()
    CMDB_NETWORK = (("inference-http", "127.0.0.1", 8080),)
