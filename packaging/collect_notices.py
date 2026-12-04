"""Copy available distribution notices and an inventory for later license review."""
import importlib.metadata as md
import json
import re
import shutil
import sys
from pathlib import Path

out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
inventory=[]
for dist in md.distributions():
    name=dist.metadata.get('Name','unknown')
    safe=re.sub(r'[^a-zA-Z0-9._-]','_',name)
    row={'name':name,'version':dist.version,'license':dist.metadata.get('License'),
         'license_expression':dist.metadata.get('License-Expression'),'notices':[]}
    for entry in dist.files or []:
        p=Path(str(entry))
        if not any(part.endswith('.dist-info') for part in p.parts):
            continue
        if not any(part.lower().startswith(('license','licence','copying','notice','authors')) for part in p.parts):
            continue
        source=Path(dist.locate_file(entry))
        if source.is_file():
            dest=out/safe/Path(*p.parts[1:])
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source,dest)
            row['notices'].append(str(dest.relative_to(out)))
    inventory.append(row)
(out/'dependency_inventory.json').write_text(json.dumps(inventory,indent=2,ensure_ascii=False),encoding='utf-8')
