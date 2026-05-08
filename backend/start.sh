#!/bin/bash

echo "==================================="
echo "Fake News Detection API Server"
echo "==================================="
echo ""

# 檢查虛擬環境
if [ ! -d "../.venv" ]; then
    echo " Virtual environment not found at ../.venv"
    echo "Please create one with: python -m venv .venv"
    exit 1
fi

# 激活虛擬環境
echo " Activating virtual environment..."
source ../.venv/bin/activate

# 檢查依賴
echo " Checking dependencies..."
pip show flask > /dev/null 2>&1
if [ $? -ne 0 ]; then
    echo "  Flask not installed. Installing dependencies..."
    pip install -r requirements.txt
fi

# 創建日誌目錄
mkdir -p logs

# 啓動服務器
echo ""
echo " Starting API server..."
echo "   Host: 0.0.0.0"
echo "   Port: 5000"
echo ""
echo " API Endpoints:"
echo "   - GET  /health                 Health check"
echo "   - POST /api/crawl              Crawl news URL"
echo "   - POST /api/detect             Detect fake news (manual input)"
echo "   - POST /api/detect-from-url    Detect fake news from URL"
echo ""
echo "Press Ctrl+C to stop"
echo ""

python app.py --host 0.0.0.0 --port 5000

# 當服務器停止時
echo ""
echo " Server stopped"
