"""Create tensor-only shards of the public image encoder after verifying the complete release."""
from pathlib import Path
import json,hashlib,struct
base=Path(__file__).parent
p=base/'model.safetensors'
assert hashlib.file_digest(p.open('rb'),'sha256').hexdigest()=='3cf55dd2df6231b16b07a77f6a88b2c47cf352bac03ffe357cb603f53ea6400a'
f=p.open('rb')
n=int.from_bytes(f.read(8),'little')
d=json.loads(f.read(n))
keys=[k for k in d if k.startswith(('model.visual.','feature_aggregator.','windowing_layer.'))]
lines=[]
for i in range(8):
    meta={};body=bytearray()
    for k in keys[i::8]:
        v=d[k].copy()
        a,b=v['data_offsets']
        f.seek(n+8+a)
        v['data_offsets']=[len(body),len(body)+b-a]
        body.extend(f.read(b-a))
        meta[k]=v
    h=json.dumps(meta).encode();h+=b' '*(-len(h)%8)
    shard=base/f'vision{i}.safetensors'
    with shard.open('wb') as out:
        out.write(struct.pack('<Q',len(h)));out.write(h);out.write(body)
    lines.append(hashlib.file_digest(shard.open('rb'),'sha256').hexdigest()+'  '+shard.name)
(base/'vision.sha256').write_text('\n'.join(lines)+'\n',newline='\n')
print(len(keys),'image tensors')
