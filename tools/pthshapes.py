"""Print tensor names and shapes from the pickle at the start of a torch zip
checkpoint, without torch and without the rest of the file."""
import pickle, struct, sys, collections
f = open(sys.argv[1], 'rb')
sig, = struct.unpack('<I', f.read(4)); assert sig == 0x04034b50
f.seek(26); n, m = struct.unpack('<HH', f.read(4)); name = f.read(n).decode(); f.read(m)
hdr = open(sys.argv[1], 'rb'); hdr.seek(8); method, = struct.unpack('<H', hdr.read(2))
assert method == 0, method
hdr.seek(18); csize, usize = struct.unpack('<II', hdr.read(8))
data = f.read(4 << 20)
class T:
    def __init__(s, shape, dtype): s.shape, s.dtype = shape, dtype
def rebuild(storage, off, size, stride, *a): return T(tuple(size), storage)
class U(pickle.Unpickler):
    def find_class(s, mod, nm):
        if nm.startswith('_rebuild_tensor'): return rebuild
        if mod == 'collections' and nm == 'OrderedDict': return collections.OrderedDict
        if mod.startswith('torch'): return lambda *a, **k: nm
        return type(nm, (), {'__init__': lambda self, *a, **k: None, '__setstate__': lambda self, st: self.__dict__.update(st if isinstance(st, dict) else {}) , '__repr__': lambda self: nm + str(self.__dict__)})
    def persistent_load(s, pid): return pid[1] if isinstance(pid[1], str) else str(pid[1])
obj = U(__import__('io').BytesIO(data)).load()
print(name, type(obj), list(obj.keys()) if isinstance(obj, dict) else '')
def walk(d, p=''):
    for k, v in d.items():
        if isinstance(v, dict): walk(v, p + str(k) + '.')
        elif isinstance(v, T): print('%-60s %s' % (p + str(k), v.shape))
        elif p == '': print(k, repr(v)[:1500])
sd = obj.get('model', obj)
walk({'model': sd} if 'model' in obj else obj)
for k in obj:
    if k != 'model' and not isinstance(obj[k], dict): print(k, repr(obj[k])[:1500])
