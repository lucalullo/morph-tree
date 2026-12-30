"""Platform wheel hook;C ABI avoids a dependency on the CPython extension ABI."""
import importlib.util
from pathlib import Path
from hatchling.builders.hooks.plugin.interface import BuildHookInterface

class CustomBuildHook(BuildHookInterface):
    def initialize(self,version,build_data):
        if self.target_name!='wheel':return
        path=Path(self.root)/'tools/build_native.py';spec=importlib.util.spec_from_file_location('morphtree_owned_build',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        key=module.platform_key()
        # Source installs compile locally. A wheel installation never executes
        # this hook. Existing owned binaries are accepted only by their hashes.
        if not module.prebuilt_matches(key):module.build()
        module.refresh_identity();build_data['pure_python']=False;build_data['tag']='py3-none-'+key
