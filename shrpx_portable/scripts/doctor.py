import os, platform, subprocess, sys, time
import torch

print("OS        :", platform.system(), platform.release())
print("Python    :", sys.version.split()[0])
print("Torch     :", torch.__version__, "| cuda build:", torch.version.cuda)
print("CPU cores :", os.cpu_count())

ps = ("Get-CimInstance Win32_VideoController | ForEach-Object { 'GPU: ' + $_.Name }; "
      "'RAM: ' + [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1); "
      "'CPU: ' + (Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)")
try:
    out = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                         capture_output=True, text=True, timeout=60).stdout
    print(out.strip())
except Exception as e:
    print("hw probe failed:", e)

dev = "cuda" if torch.cuda.is_available() else "cpu"
dt = torch.float32
if dev == "cuda":
    p = torch.cuda.get_device_properties(0)
    print("VRAM      :", round(p.total_memory / 1024**3, 1), "GB")
    dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
print("device    :", dev, dt)

n = 2048
a = torch.randn(n, n, device=dev, dtype=dt)
b = torch.randn(n, n, device=dev, dtype=dt)
for _ in range(3):
    a @ b
if dev == "cuda":
    torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(10):
    a @ b
if dev == "cuda":
    torch.cuda.synchronize()
sec = time.perf_counter() - t0
print("matmul    : %.1f ms | %.3f TFLOP/s" % (sec / 10 * 1000, 2 * n**3 * 10 / sec / 1e12))
print("DONE")