{ pkgs ? import <nixpkgs> { } }:

let python = pkgs.python312;
in pkgs.mkShell {
  packages = with pkgs; [
    uv
    python
    git
    pkg-config
    gcc

    # minimal runtime libs some wheels may need
    openssl
    zlib
    libffi
    stdenv.cc.cc.lib
  ];

  # ❌ 不要在這裡設定 LD_LIBRARY_PATH，會覆蓋掉 /run/opengl-driver/lib
  # LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [ ... ];

  shellHook = ''
    export UV_LINK_MODE=copy

    # ✅ 1) NVIDIA driver libs（NixOS 通常在這）
    if [ -d /run/opengl-driver/lib ]; then
      export LD_LIBRARY_PATH="/run/opengl-driver/lib:$LD_LIBRARY_PATH"
    fi

    # ✅ 2) 追加常見 runtime libs（不要覆蓋）
    export LD_LIBRARY_PATH="${pkgs.openssl}/lib:${pkgs.zlib}/lib:${pkgs.libffi}/lib:${pkgs.stdenv.cc.cc.lib}/lib:$LD_LIBRARY_PATH"

    # Ensure a project-local venv exists and is active,
    # so `python` points to the uv-managed environment by default.
    if [ ! -d ".venv" ]; then
      echo "🧪 Creating .venv via uv..."
      uv venv --python ${python}/bin/python .venv
    fi

    # Activate venv (makes `python`/`pip` default to .venv)
    source .venv/bin/activate

    echo "🐍 python=$(python -V)  uv=$(uv --version | head -n1)"
    echo "✅ using venv: $VIRTUAL_ENV"
    echo "🔧 opengl-driver in LD_LIBRARY_PATH? $(echo "$LD_LIBRARY_PATH" | grep -q /run/opengl-driver/lib && echo yes || echo no)"
    echo "➡️  Next:"
    echo "   uv sync"
    echo "   python -c \"import torch; print(torch.__version__, torch.cuda.is_available(), torch.version.cuda)\""
  '';
}
