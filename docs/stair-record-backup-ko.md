<!-- Author: Codex (IIC) -->
# Windows에 계단 기록 백업하기

G1 컨테이너에서 녹화가 끝난 뒤 `ros2 bag info` 출력에서 **RGB 이미지, 깊이 이미지, 깊이 보정 정보** 세 토픽의 `Count`가 각각 1 이상인지 확인한다. 연구실의 기본 RGB는 `/g1/unitree_front/color/image_raw`, USB D435i에서 직접 발행한 RGB는 `/g1/head/color/image_raw`다. 깊이 이미지는 두 구성 모두 `/g1/head/depth/image_rect_raw`다. [G1 컨테이너에서 RGB·깊이 기록 및 확인](operator-features-ko.md#record-depth)

아래 **Windows PowerShell** 절차는 컨테이너의 `/workspace/runs/<RUN_ID>/` 전체를 복사한다. 기본 RGB·깊이 ROS bag(`camera-bag/`)과 같은 기록에 저장한 분석용 원본 깊이(`depth/`), 실측 메모, 보정·처리 결과가 함께 옮겨진다. 이전에 `g1 camera record-ros`로 깊이만 저장한 기록도 백업할 수 있다. [깊이 기록 보정 및 치수 계산](stair-record-processing-ko.md)

## 1. Windows로 가져오기

**Windows PowerShell · 백업을 보관할 폴더에서 실행**

PC2에 유선으로 연결하고 G1에서 출력한 기록 이름을 입력한다. SSH가 계정 인증을 요청하면 PC2 접속 때 쓰는 방식으로 로그인한다. Windows 기본 OpenSSH 클라이언트와 `tar.exe`를 사용한다.

```powershell
$RunId = Read-Host 'G1에서 기록한 RUN_ID'
if ($RunId -cnotmatch '\A[A-Za-z0-9][A-Za-z0-9_-]{0,63}\z') { throw 'RUN_ID를 확인하세요.' }

$Archive = "$RunId.tar.gz"
$Partial = "$Archive.partial"
if ((Test-Path -LiteralPath $Archive) -or (Test-Path -LiteralPath $Partial)) {
    throw '같은 이름의 파일이 있습니다. 새 백업 폴더에서 실행하세요.'
}

cmd.exe /d /c "ssh.exe -T unitree@192.168.123.164 docker exec jsj-g1-tools tar -C /workspace/runs -czf - $RunId > $Partial"
if ($LASTEXITCODE -ne 0) { throw '전송에 실패했습니다. SSH 연결과 G1의 RUN_ID를 확인하세요.' }

$Files = @(tar.exe -tzf $Partial)
if ($LASTEXITCODE -ne 0) { throw '압축 파일을 읽을 수 없습니다.' }
$BagFiles = @($Files -clike "$RunId/camera-bag/*")
$HasBag = $Files -ccontains "$RunId/camera-bag/metadata.yaml"
$HasDepth = $Files -ccontains "$RunId/depth/manifest.json"
if ($BagFiles.Count -gt 0) {
    if (-not $HasBag -or @($BagFiles -clike '*.db3').Count -eq 0) { throw 'ROS bag의 metadata.yaml 또는 db3 파일이 누락되었습니다.' }
} elseif ($HasDepth) {
    Write-Output '기존 깊이 기록(depth/)을 백업했습니다. 이번에 RGB도 녹화했다면 RUN_ID를 다시 확인하세요.'
} else {
    throw 'RGB·깊이 ROS bag 또는 분석용 깊이 기록을 찾을 수 없습니다.'
}
Rename-Item -LiteralPath $Partial -NewName $Archive
Get-Item -LiteralPath $Archive | Select-Object FullName, Length
```

마지막 줄이 Windows에 저장한 파일의 전체 경로와 크기를 표시한다. Windows PowerShell 5.1에서도 압축 바이트가 그대로 저장되도록 전송 한 줄의 출력은 `cmd.exe`가 파일로 받는다. 전송 오류가 생기면 `.partial` 파일이 남을 수 있다. 보정이나 분석을 나중에 마쳤다면 새 백업 폴더에서 같은 기록을 다시 가져온다.

## 2. 백업을 열어 확인하기

**Windows PowerShell · 같은 창에서 압축 풀기**

```powershell
if (Test-Path -LiteralPath $RunId) { throw '같은 이름의 폴더가 있습니다. 빈 위치에서 압축을 푸세요.' }
tar.exe -xzf $Archive
if ($LASTEXITCODE -ne 0) { throw '압축 해제에 실패했습니다.' }
if ($HasBag) {
    Get-ChildItem -LiteralPath "$RunId/camera-bag" | Select-Object Name, Length
}
if ($HasDepth) {
    Get-Content -Raw -LiteralPath "$RunId/depth/manifest.json" | ConvertFrom-Json |
        Select-Object run_id, complete, frame_count, depth_scale_m
}
```

기본 녹화의 `camera-bag/`에는 `metadata.yaml`과 실제 ROS 메시지를 담은 `.db3` 파일이 있다. 분석용 깊이도 기록했다면 추가로 표시된 `run_id`가 입력값과 일치하고 `complete`가 `True`, `frame_count`가 1 이상인지 확인한다. `depth/frames/`에는 16비트 깊이 배열, `depth/frames.jsonl`에는 각 배열의 파일명과 시각이 있다.
