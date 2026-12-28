"""Read the macOS physical footprint (including compressed pages) and VM pressure."""
import ctypes as ct, os, sys
from pathlib import Path
import fcntl
from contextlib import contextmanager

MIB=1<<20
HERE=Path(__file__).resolve().parent
class MemorySafety(RuntimeError):
    pass

class Swap(ct.Structure):
    _fields_=[("total",ct.c_uint64),("available",ct.c_uint64),("used",ct.c_uint64),
              ("pagesize",ct.c_uint32),("encrypted",ct.c_int32)]

def darwin():
    if sys.platform!="darwin":
        raise MemorySafety("This resource monitor requires macOS.")
    lib=ct.CDLL("/usr/lib/libSystem.B.dylib",use_errno=True)
    lib.proc_pid_rusage.argtypes=[ct.c_int,ct.c_int,ct.c_void_p]
    lib.proc_pid_rusage.restype=ct.c_int
    lib.sysctlbyname.argtypes=[ct.c_char_p,ct.c_void_p,ct.POINTER(ct.c_size_t),ct.c_void_p,ct.c_size_t]
    lib.sysctlbyname.restype=ct.c_int
    return lib
lib=darwin()

def sysctl(name,ctype):
    val=ctype();size=ct.c_size_t(ct.sizeof(val))
    if lib.sysctlbyname(name,ct.byref(val),ct.byref(size),None,0)!=0 or size.value!=ct.sizeof(val):
        raise MemorySafety("无法核验 "+name.decode()+" "+os.strerror(ct.get_errno()))
    return val
def memory():
    return dict(pressure=sysctl(b'kern.memorystatus_vm_pressure_level',ct.c_int).value,
                swap_mib=int(sysctl(b'vm.swapusage',Swap).used/MIB))
def total_mib():
    return sysctl(b'hw.memsize',ct.c_uint64).value//MIB
def usage(pid=None):
    # struct rusage_info_v0, /usr/include/sys/resource.h, 16-byte UUID then 10 uint64 fields.
    data=(ct.c_uint64*12)()
    if lib.proc_pid_rusage(pid or os.getpid(),0,ct.byref(data))!=0:
        if ct.get_errno()==3:raise ProcessLookupError(pid)
        raise MemorySafety("Cannot inspect footprint: "+os.strerror(ct.get_errno()))
    return dict(footprint_mib=round(data[9]/MIB,1),resident_mib=round(data[8]/MIB,1))
@contextmanager
def one_batch():
    # A lock tied to the running process, never a persistent service.
    fd=os.open(HERE/'active.lock',os.O_RDWR|os.O_CREAT|os.O_NOFOLLOW,0o600)
    try:
        try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:raise MemorySafety("已有本机实验正在运行，拒绝并行启动。") from exc
        yield
    finally:os.close(fd)
if __name__=="__main__":
    print(total_mib(),memory(),usage())

def trim():
    """Advise only the caller's allocator to release unused pages on macOS."""
    release=lib.malloc_zone_pressure_relief
    release.argtypes=[ct.c_void_p,ct.c_size_t]
    release.restype=ct.c_size_t
    return int(release(None,0))//MIB

def children(ppid):
    fn=lib.proc_listchildpids
    fn.argtypes=[ct.c_int,ct.c_void_p,ct.c_int]
    fn.restype=ct.c_int
    ids=(ct.c_int*128)()
    n=fn(ppid,ct.byref(ids),ct.sizeof(ids))
    if n<0:
        if ct.get_errno()==3:return []
        raise MemorySafety("读取本次批次子进程失败")
    if n>=len(ids):raise MemorySafety("本次子进程超限")
    return [pid for pid in ids[:n] if pid>0]
def tree(pid):
    queue=[pid];out={}
    while queue:
        current=queue.pop()
        if current in out:continue
        try:out[current]=usage(current)['footprint_mib']
        except ProcessLookupError:continue
        queue.extend(children(current))
        if len(out)>64:raise MemorySafety('本次子进程超限')
    return out
