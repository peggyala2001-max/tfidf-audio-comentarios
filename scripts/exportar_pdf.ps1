# Exporta el informe Word a PDF con Microsoft Word (actualiza campos antes de guardar).
param([string]$Docx, [string]$Pdf)
$word = New-Object -ComObject Word.Application
$word.Visible = $false
try {
    $doc = $word.Documents.Open($Docx, $false, $true)
    $doc.Fields.Update() | Out-Null
    $doc.ExportAsFixedFormat($Pdf, 17)   # 17 = wdExportFormatPDF
    $doc.Close($false)
    Write-Output "PDF generado: $Pdf"
} finally {
    $word.Quit()
}
