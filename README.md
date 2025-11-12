 # CUDA対応PyTorchアプリのバイナリ配布例

本リポジトリは、PyTorch (CUDA対応ビルド) を利用した簡単な正弦波回帰アプリケーションを、
Nuitka を用いてスタンドアロン実行ファイルとしてパッケージングする手順をまとめたサンプルです。

## プロジェクト構成

- `main.py`  
  単純なMLPで正弦波を近似し、CUDAが利用可能ならGPUで学習を行うスクリプト。
- `requirements.txt`  
  Nuitka や PyTorch (+cu121) など必要ライブラリの固定バージョン一覧。
- `build.bat`  
  Nuitka によるスタンドアロンビルド用のバッチスクリプト。

## セットアップ

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> **補足**  
> PyTorch は `torch==2.5.1+cu121` を利用しています。CUDA対応版でも CPU 実行が可能です。

## 開発用の実行

```powershell
python main.py
```

CUDA対応GPUが利用可能な場合は自動的にGPU上で学習します。

## Nuitka でのスタンドアロンビルド

まずは `build.bat` の内容に従ってビルドしてください。

```powershell
.venv\Scripts\Activate.ps1
build.bat
```

`main.dist\main.exe` にスタンドアロン実行ファイルが生成されます。  
最初は `--onefile` オプションを付けずに `main.dist` フォルダ内で動作確認するのがおすすめです。

### 一般的な注意点

- Torch プラグインのJIT設定:  
  スタンドアロンモードではTorch JITが無効化されるため、必要なら  
  `--module-parameter=torch-disable-jit=no` を付与します。
- 取りこぼし防止:  
  追加依存がある場合は `--include-package=パッケージ名` や  
  `--include-data-dir` を活用して明示的に同梱します。
- 生成物の除外:  
  `main.build/`, `main.dist/`, `main.exe` などは `.gitignore` で除外してください。

## ライセンス

サンプルコードです。必要に応じてご自由に改変してください。
