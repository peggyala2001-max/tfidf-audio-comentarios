# Sintetiza archivos WAV a partir de un CSV (id;voz;velocidad;texto) usando las voces
# neuronales/OneCore de Windows (Windows.Media.SpeechSynthesis). Uso:
#   powershell -ExecutionPolicy Bypass -File tts_windows.ps1 -Entrada lista.csv -Salida carpeta
param(
    [Parameter(Mandatory = $true)][string]$Entrada,
    [Parameter(Mandatory = $true)][string]$Salida
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Media.SpeechSynthesis.SpeechSynthesizer, Windows.Media.SpeechSynthesis, ContentType = WindowsRuntime]
$null = [Windows.Storage.Streams.DataReader, Windows.Storage.Streams, ContentType = WindowsRuntime]

$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
        $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and
        $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
function Esperar($operacion, [Type]$tipo) {
    $tarea = $asTaskGeneric.MakeGenericMethod($tipo).Invoke($null, @($operacion))
    $tarea.Wait(-1) | Out-Null
    $tarea.Result
}

New-Item -ItemType Directory -Force -Path $Salida | Out-Null
$sintetizador = New-Object Windows.Media.SpeechSynthesis.SpeechSynthesizer
$voces = @{}
foreach ($v in [Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices) { $voces[$v.DisplayName] = $v }

$filas = Import-Csv -Path $Entrada -Delimiter ';' -Encoding UTF8
$n = 0
foreach ($fila in $filas) {
    $destino = Join-Path $Salida ($fila.id + '.wav')
    if (Test-Path $destino) { $n++; continue }
    $sintetizador.Voice = $voces[$fila.voz]
    $sintetizador.Options.SpeakingRate = [double]::Parse($fila.velocidad, [Globalization.CultureInfo]::InvariantCulture)
    $flujo = Esperar ($sintetizador.SynthesizeTextToStreamAsync($fila.texto)) ([Windows.Media.SpeechSynthesis.SpeechSynthesisStream])
    $lector = New-Object Windows.Storage.Streams.DataReader($flujo.GetInputStreamAt(0))
    $tam = [uint32]$flujo.Size
    $null = Esperar ($lector.LoadAsync($tam)) ([uint32])
    $bytes = New-Object byte[] $tam
    $lector.ReadBytes($bytes)
    [IO.File]::WriteAllBytes($destino, $bytes)
    $lector.Dispose(); $flujo.Dispose()
    $n++
}
Write-Output "Audios disponibles: $n"
