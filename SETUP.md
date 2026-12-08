# 🚴 BikeShare Demand Planner - Setup Guide

Complete installation and configuration guide for the BikeShare Demand Planner application.

---

## 📋 Table of Contents

1. [Prerequisites](#prerequisites)
2. [Quick Start](#quick-start)
3. [Detailed Installation](#detailed-installation)
4. [Configuration](#configuration)
5. [Running the Application](#running-the-application)
6. [Troubleshooting](#troubleshooting)
7. [Development Setup](#development-setup)
8. [Deployment](#deployment)

---

## ✅ Prerequisites

### Required Software

| Software | Minimum Version | Recommended | Purpose |
|----------|----------------|-------------|---------|
| **Python** | 3.8+ | 3.10+ | Core runtime |
| **pip** | 21.0+ | Latest | Package manager |
| **Git** | 2.0+ | Latest | Version control |

### System Requirements

- **OS**: Windows 10+, macOS 10.14+, or Linux (Ubuntu 20.04+)
- **RAM**: 4 GB minimum, 8 GB recommended
- **Storage**: 1 GB free space
- **Internet**: Required for initial setup (package downloads)

### Check Your Environment

```bash
# Check Python version (should be 3.8+)
python --version

# Check pip version
pip --version

# Check Git (optional, for cloning)
git --version
```

---

## 🚀 Quick Start

### For the Impatient

```bash
# 1. Clone or download the repository
git clone <repository-url>
cd bike_share_demand_planner

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the application
streamlit run application/app.py
```

**That's it!** The application will open in your browser at `http://localhost:8501`

---

## 📦 Detailed Installation

### Step 1: Get the Code

**Option A: Clone with Git (Recommended)**

```bash
git clone <repository-url>
cd bike_share_demand_planner
```

**Option B: Download ZIP**

1. Download the repository as a ZIP file
2. Extract to your desired location
3. Open terminal/command prompt in the extracted folder

```bash
cd path/to/bike_share_demand_planner
```

### Step 2: Set Up Python Environment

**Option A: Using Virtual Environment (Recommended)**

```bash
# Create virtual environment
python -m venv venv

# Activate it
# On Windows:
venv\Scripts\activate

# On macOS/Linux:
source venv/bin/activate

# Your prompt should now show (venv)
```

**Option B: Using conda**

```bash
# Create conda environment
conda create -n bikeshare python=3.10

# Activate it
conda activate bikeshare
```

**Option C: Global Installation (Not Recommended)**

Skip virtual environment and install directly (may cause conflicts).

### Step 3: Install Dependencies

```bash
# Install all required packages
pip install -r requirements.txt

# This will install:
# - streamlit (web application framework)
# - pandas (data manipulation)
# - numpy (numerical computations)
# - lightgbm (machine learning model)
# - statsmodels (SARIMA model)
# - plotly (interactive charts)
# - shap (model explainability)
# - joblib (model serialization)
# - requests (weather API)
```

**Expected output:**
```
Successfully installed streamlit-1.68.0 pandas-3.1.2 numpy-2.5.5 ...
```

### Step 4: Verify Installation

```bash
# Check if Streamlit is installed
streamlit --version

# Should output something like:
# Streamlit, version 1.68.0
```

**Test imports:**

```bash
python -c "import streamlit, pandas, numpy, lightgbm, statsmodels, plotly, shap; print('All imports successful!')"
```

---

## ⚙️ Configuration

### Database Setup

The application uses SQLite for data storage. The database is created automatically on first run.

**Default location:**
```
application/data/forecasts.db
```

**To reset the database:**

```bash
# Stop the application first, then:
rm application/data/forecasts.db  # macOS/Linux
del application\data\forecasts.db  # Windows

# Restart the application - fresh database will be created
```

### Application Settings

**Streamlit Configuration (Optional)**

Create `.streamlit/config.toml` for custom settings:

```toml
[theme]
primaryColor = "#FFEB3B"
backgroundColor = "#FFFBEB"
secondaryBackgroundColor = "#FFFFFF"
textColor = "#000000"
font = "sans serif"

[server]
port = 8501
enableCORS = false
enableXsrfProtection = true
maxUploadSize = 200

[browser]
gatherUsageStats = false
```

### Weather API (Optional)

For LightGBM with weather features:

1. Get API key from [OpenWeatherMap](https://openweathermap.org/api) (free tier available)
2. Create `.env` file in project root:

```env
OPENWEATHER_API_KEY=your_api_key_here
```

**Note:** Weather features are optional. The application works without them.

### Model Files

Pre-trained models are included in the `models/` directory:

- `best_lightgbm_model.pkl` - LightGBM model
- `best_sarima_model.pkl` - SARIMA model  
- `best_seasonal_config.json` - Seasonal Naive configuration

**To retrain models** (optional):

```bash
python train_weather_model.py
```

---

## 🎯 Running the Application

### Standard Launch

```bash
# From project root directory
streamlit run application/app.py
```

**Expected output:**
```
  You can now view your Streamlit app in your browser.

  Local URL: http://localhost:8501
  Network URL: http://192.168.1.X:8501
```

### Custom Port

```bash
streamlit run application/app.py --server.port 8080
```

### Production Mode

```bash
streamlit run application/app.py --server.headless true
```

### Background Process

**On Windows (PowerShell):**
```powershell
Start-Process streamlit -ArgumentList "run application/app.py" -WindowStyle Hidden
```

**On macOS/Linux:**
```bash
nohup streamlit run application/app.py > app.log 2>&1 &
```

**To stop background process:**
```bash
# Find process ID
ps aux | grep streamlit

# Kill process
kill <PID>
```

### Access the Application

1. **Local Access:** Open browser to `http://localhost:8501`
2. **Network Access:** Use the Network URL for access from other devices on same network
3. **First Load:** May take 10-15 seconds for initial startup

---

## 🔧 Troubleshooting

### Common Issues

#### Issue 1: "streamlit: command not found"

**Problem:** Streamlit not in PATH

**Solution:**
```bash
# Check if installed
pip list | grep streamlit

# If not found, install again
pip install streamlit

# If using virtual environment, make sure it's activated
source venv/bin/activate  # macOS/Linux
venv\Scripts\activate     # Windows
```

#### Issue 2: "ModuleNotFoundError: No module named 'X'"

**Problem:** Missing dependency

**Solution:**
```bash
# Install missing package
pip install <package-name>

# Or reinstall all dependencies
pip install -r requirements.txt --force-reinstall
```

#### Issue 3: "Port 8501 is already in use"

**Problem:** Another Streamlit instance running

**Solution:**
```bash
# Option 1: Use different port
streamlit run application/app.py --server.port 8502

# Option 2: Kill existing process
# On Windows:
taskkill /F /IM streamlit.exe

# On macOS/Linux:
pkill -f streamlit
```

#### Issue 4: "Database is locked"

**Problem:** Multiple instances accessing database

**Solution:**
```bash
# Stop all Streamlit instances
# Delete lock file (if exists)
rm application/data/forecasts.db-journal

# Restart application
```

#### Issue 5: Models not loading

**Problem:** Missing or corrupted model files

**Solution:**
```bash
# Check if model files exist
ls -la models/

# If missing, they should be in repository
# If corrupted, retrain:
python train_weather_model.py
```

#### Issue 6: Python version mismatch

**Problem:** Using Python < 3.8

**Solution:**
```bash
# Install Python 3.10+ from python.org
# Create new virtual environment with correct version
python3.10 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Performance Issues

#### Slow Loading

**Symptoms:** Application takes >30 seconds to load

**Solutions:**
1. Check internet connection (first run downloads packages)
2. Reduce data size in `data/hour.csv` (for testing)
3. Increase system RAM allocation
4. Close other applications

#### High Memory Usage

**Symptoms:** System becomes slow when running

**Solutions:**
1. Restart Streamlit application
2. Clear browser cache
3. Use lighter model (Seasonal Naive instead of LightGBM)
4. Increase swap space

### Display Issues

#### Broken UI/Missing Styles

**Solution:**
```bash
# Clear Streamlit cache
streamlit cache clear

# Restart application
```

#### Charts not displaying

**Solution:**
```bash
# Check if plotly is installed
pip show plotly

# Reinstall if needed
pip install --upgrade plotly
```

---

## 👨‍💻 Development Setup

### Additional Tools for Development

```bash
# Install development dependencies
pip install pytest black flake8 mypy ipython jupyter

# Or use requirements-dev.txt if available
pip install -r requirements-dev.txt
```

### Code Formatting

```bash
# Format code with Black
black application/

# Check style with flake8
flake8 application/
```

### Running Tests

```bash
# Run all tests
pytest

# Run specific test file
pytest test_models.py

# Run with coverage
pytest --cov=application tests/
```

### Jupyter Notebooks (Optional)

```bash
# Start Jupyter
jupyter notebook

# Or JupyterLab
jupyter lab
```

### Git Workflow

```bash
# Create feature branch
git checkout -b feature/your-feature-name

# Make changes and commit
git add .
git commit -m "Description of changes"

# Push to remote
git push origin feature/your-feature-name
```

### IDE Setup

**VS Code (Recommended)**

1. Install Python extension
2. Open project folder
3. Select Python interpreter: `Ctrl+Shift+P` → "Python: Select Interpreter" → Choose venv

**Recommended Extensions:**
- Python (Microsoft)
- Pylance
- Python Docstring Generator
- GitLens

**PyCharm**

1. Open project
2. Settings → Project → Python Interpreter
3. Add virtual environment interpreter

---

## 🚢 Deployment

### Local Network Deployment

**Share with others on same network:**

```bash
# Note your Network URL from Streamlit output
streamlit run application/app.py

# Share the Network URL (e.g., http://192.168.1.X:8501)
# Others can access from their browsers
```

### Cloud Deployment

#### Streamlit Cloud (Easiest)

1. Push code to GitHub
2. Visit [share.streamlit.io](https://share.streamlit.io)
3. Connect your repository
4. Deploy!

**Requirements:**
- Public GitHub repository
- `requirements.txt` in root
- Main app at `application/app.py`

#### Heroku

```bash
# Create Procfile
echo "web: streamlit run application/app.py --server.port $PORT" > Procfile

# Create setup.sh
cat > setup.sh << 'EOF'
mkdir -p ~/.streamlit/
echo "[server]
headless = true
port = $PORT
enableCORS = false
" > ~/.streamlit/config.toml
EOF

# Deploy
heroku create your-app-name
git push heroku main
```

#### Docker

```dockerfile
# Dockerfile
FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8501

CMD ["streamlit", "run", "application/app.py"]
```

**Build and run:**
```bash
docker build -t bikeshare-planner .
docker run -p 8501:8501 bikeshare-planner
```

#### AWS EC2

1. Launch EC2 instance (Ubuntu)
2. SSH into instance
3. Install Python and dependencies
4. Clone repository
5. Run with systemd service:

```ini
# /etc/systemd/system/bikeshare.service
[Unit]
Description=BikeShare Demand Planner
After=network.target

[Service]
User=ubuntu
WorkingDirectory=/home/ubuntu/bike_share_demand_planner
ExecStart=/home/ubuntu/venv/bin/streamlit run application/app.py
Restart=always

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl enable bikeshare
sudo systemctl start bikeshare
```

---

## 📚 Additional Resources

### Documentation

- [Streamlit Documentation](https://docs.streamlit.io)
- [LightGBM Guide](https://lightgbm.readthedocs.io)
- [SARIMA Tutorial](https://www.statsmodels.org/stable/examples/notebooks/generated/statespace_sarimax_stata.html)
- [Plotly Charts](https://plotly.com/python/)

### Support

- **Issues:** Open an issue on GitHub
- **Questions:** Check existing documentation
- **Contributions:** Pull requests welcome!

### Project Structure

```
bike_share_demand_planner/
├── application/           # Main application code
│   ├── app.py            # Entry point
│   ├── components/       # UI components
│   ├── pages/            # Streamlit pages
│   ├── utils/            # Utility modules
│   ├── styles/           # CSS styles
│   └── data/             # Database storage
├── data/                 # Training data
│   └── hour.csv          # Original dataset
├── models/               # Trained models
├── explainability/       # SHAP files
├── predictions/          # Forecast outputs
├── results/              # Evaluation results
├── requirements.txt      # Python dependencies
├── README.md             # Project overview
├── SETUP.md              # This file
└── .gitignore           # Git ignore rules
```

---

## ✅ Verification Checklist

Before considering setup complete, verify:

- [ ] Python 3.8+ installed and accessible
- [ ] Virtual environment created and activated
- [ ] All dependencies installed (`pip list` shows all packages)
- [ ] Application starts without errors
- [ ] Can access `http://localhost:8501` in browser
- [ ] Can navigate to Model Selection page
- [ ] Can see historical data charts
- [ ] Database file created in `application/data/`
- [ ] No error messages in terminal

**If all checked, setup is complete! 🎉**

---

## 🎓 Next Steps

1. **Explore the Application:**
   - Navigate through all pages
   - Try generating a forecast
   - View historical data

2. **Read the Documentation:**
   - Check `README.md` for project overview
   - Review model explanations on Explainability page

3. **Try Different Models:**
   - Compare LightGBM, SARIMA, and Seasonal Naive
   - Enter actual demand data
   - View performance metrics

4. **Customize:**
   - Modify Neubrutalism styles in `application/styles/`
   - Adjust model parameters
   - Add custom analysis

5. **Contribute:**
   - Report bugs
   - Suggest features
   - Submit pull requests

---

## 📞 Getting Help

**If you encounter issues not covered here:**

1. Check the [Troubleshooting](#troubleshooting) section
2. Review terminal error messages carefully
3. Search for similar issues online
4. Open an issue with:
   - Your OS and Python version
   - Complete error message
   - Steps to reproduce
   - What you've tried

**Common Error Messages and Solutions:**

| Error | Likely Cause | Solution |
|-------|-------------|----------|
| `ModuleNotFoundError` | Missing package | `pip install <package>` |
| `PermissionError` | File locked | Close other instances |
| `Address already in use` | Port in use | Use different port |
| `SQLite3.OperationalError` | Database locked | Stop all instances |
| `ImportError: DLL load failed` | C++ redistributable missing (Windows) | Install [VC++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe) |

---

## 🏆 Success!

Congratulations on setting up the BikeShare Demand Planner! 

You now have a fully functional bike rental forecasting system with:
- Three different forecasting models
- Interactive visualizations
- Natural language explanations
- Performance tracking
- Beautiful Neubrutalism UI

**Happy forecasting! 🚴‍♂️📊**

---

*Last Updated: December 2024*  
*Version: 1.0.0*  
*Python: 3.8+*  
*Streamlit: 1.28.0+*
