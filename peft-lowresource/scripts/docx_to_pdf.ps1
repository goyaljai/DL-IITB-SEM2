param([string]$In, [string]$Out)
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$doc = $word.Documents.Open((Resolve-Path $In).Path, $false, $true)
$doc.ExportAsFixedFormat($Out, 17)
$doc.Close($false)
$word.Quit()
