<#
.SYNOPSIS
  Production Optimized Inkling 2 Mini Server for Windows 11
  (NVIDIA RTX 4060 8GB Laptop GPU + AMD Ryzen AI 9 HX 370 AVX-512 + 31GB RAM)

.DESCRIPTION
  Uses "Looped-Core-First" partial GPU MoE offloading:
    - Inkling 2 Mini loops physical layers 6..17 three times per token.
    - Pinning 5 looped-core MoE layers (blk.6..10 = 15 logical passes) plus all attention,
      embeddings, and 32K Q8_0 KV cache on the RTX 4060 8GB delivers ~3x VRAM leverage
      while staying strictly below Windows WDDM PCIe spill (~7.45 / 8.19 GB VRAM).
    - Sustained ~18.8-20.5 tok/s live decode (+97% over naive hybrid defaults).
    - Optional Pass-2/3 Inner-Loop Control Vector steering on logical layers 24..47.
#>

param(
    [string]$Bin = "D:\AI\inkling2\bin-cuda13\llama-server.exe",
    [string]$Model = "D:\AI\inkling2\models\Inkling-2-Mini-UD-IQ4_XS.gguf",
    [string]$ControlVector = "$PSScriptRoot\adapters\glacier_pass23_cvec.gguf",
    [int]$Context = 32768,
    [int]$Port = 8086,
    [int]$Threads = 12,
    [switch]$DisableControlVector
)

$argsList = @(
    "-m", $Model,
    "--jinja", "-ngl", "99", "-fa", "on", "-t", "$Threads", "-np", "1", "--load-mode", "none",
    "-ot", "blk\.([0-5]|1[1-9]|2[0-3])\.ffn_.*_exps.=CPU",
    "-c", "$Context", "-ctk", "q8_0", "-ctv", "q8_0",
    "--host", "127.0.0.1", "--port", "$Port",
    "--temp", "1.0", "--top-p", "1.0", "--top-k", "0", "--min-p", "0.0"
)

if (-not $DisableControlVector -and (Test-Path $ControlVector)) {
    $argsList += @("--control-vector", $ControlVector, "--control-vector-layer-range", "24", "47")
}

Write-Host "[Inkling2-Win11] Launching Looped-Core-First CUDA 13 + AVX-512 server on http://127.0.0.1:$Port" -ForegroundColor Cyan
& $Bin @argsList
