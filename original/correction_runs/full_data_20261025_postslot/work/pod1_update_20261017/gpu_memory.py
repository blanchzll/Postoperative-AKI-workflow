"""Task-scoped CUDA free-memory probe when NVML CLI version differs from loaded driver."""
import ctypes,json
def cuda_memory():
 cu=ctypes.CDLL("libcuda.so.1")
 def check(rc,operation):
  if rc:raise RuntimeError(f"{operation} returned CUDA error{rc}")
 cu.cuInit.argtypes=[ctypes.c_uint];cu.cuInit.restype=ctypes.c_int
 cu.cuDeviceGet.argtypes=[ctypes.POINTER(ctypes.c_int),ctypes.c_int];cu.cuDeviceGet.restype=ctypes.c_int
 cu.cuDevicePrimaryCtxRetain.argtypes=[ctypes.POINTER(ctypes.c_void_p),ctypes.c_int];cu.cuDevicePrimaryCtxRetain.restype=ctypes.c_int
 cu.cuCtxSetCurrent.argtypes=[ctypes.c_void_p];cu.cuCtxSetCurrent.restype=ctypes.c_int
 cu.cuMemGetInfo_v2.argtypes=[ctypes.POINTER(ctypes.c_size_t),ctypes.POINTER(ctypes.c_size_t)];cu.cuMemGetInfo_v2.restype=ctypes.c_int
 cu.cuDevicePrimaryCtxRelease.argtypes=[ctypes.c_int];cu.cuDevicePrimaryCtxRelease.restype=ctypes.c_int
 check(cu.cuInit(0),"cuInit");device=ctypes.c_int();check(cu.cuDeviceGet(ctypes.byref(device),0),"cuDeviceGet")
 context=ctypes.c_void_p();check(cu.cuDevicePrimaryCtxRetain(ctypes.byref(context),device.value),"cuDevicePrimaryCtxRetain")
 try:
  check(cu.cuCtxSetCurrent(context),"cuCtxSetCurrent")
  free=ctypes.c_size_t();total=ctypes.c_size_t();check(cu.cuMemGetInfo_v2(ctypes.byref(free),ctypes.byref(total)),"cuMemGetInfo_v2")
  assert 0<=free.value<=total.value and total.value>1024**3
  return {"device":0,"free_bytes":free.value,"total_bytes":total.value,"telemetry":"CUDA driver API","context_released_on_return":True}
 finally:
  check(cu.cuCtxSetCurrent(None),"clear_current_context")
  check(cu.cuDevicePrimaryCtxRelease(device.value),"cuDevicePrimaryCtxRelease")
if __name__=="__main__":print(json.dumps(cuda_memory()))
