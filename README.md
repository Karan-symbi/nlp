# Government Schemes Mobile App

A React Native mobile app that helps users discover and understand Indian government schemes using AI-powered search and summarization.

## 🏗️ Architecture

```
React Native App (Frontend) → FastAPI Backend (Python) → Fine-Tuned BART Model + CSV Dataset
```

## 🚀 Features

- **AI-Powered Search**: Semantic search using sentence-transformers
- **Smart Summaries**: AI-generated summaries using fine-tuned BART model
- **Clean Mobile UI**: Dark theme, touch-friendly interface
- **Detailed Information**: Eligibility, documents, and application links
- **Cross-Platform**: Works on Android and iOS

## 📁 Project Structure

```
├── backend/                        # FastAPI Backend
│   ├── main.py                     # Main FastAPI application
│   ├── utils/
│   │   ├── embedding_search.py     # Semantic search logic
│   │   └── text_clean.py          # Text processing utilities
│   ├── data/
│   │   └── generated_summary.csv   # Dataset
│   ├── requirements.txt            # Python dependencies
│   └── start_server.py            # Server startup script
├── frontend/                       # React Native App
│   ├── App.js                     # Main app component
│   ├── screens/
│   │   ├── SearchScreen.js        # Search interface
│   │   └── SchemeDetailScreen.js  # Scheme details
│   ├── services/
│   │   └── api.js                 # Backend API calls
│   ├── package.json               # Node.js dependencies
│   └── app.json                   # Expo configuration
└── README.md
```

## 🛠️ Setup Instructions

### Prerequisites

**Backend:**
- Python 3.8+
- Dataset: `generated_summary (1).csv`

**Frontend:**
- Node.js 16+
- Expo CLI: `npm install -g @expo/cli`

### Backend Setup

1. **Install dependencies:**
```bash
cd backend
pip install -r requirements.txt
```

2. **Start the server:**
```bash
python start_server.py
```

The server will:
- Load your fine-tuned BART model: `Karansymbi/bart-government-scheme-summarizer`
- Create embeddings using `sentence-transformers/all-mpnet-base-v2`
- Start on `http://0.0.0.0:8000`
- Show your local IP address

### Frontend Setup

1. **Install dependencies:**
```bash
cd frontend
npm install
```

2. **Update API endpoint:**
   - Open `frontend/services/api.js`
   - Replace `192.168.1.14` with your local IP (shown when backend starts)

3. **Start the app:**
```bash
npm start
```

4. **Run on device:**
   - Scan QR code with Expo Go app
   - Or press `a` for Android emulator
   - Or press `w` for web version

## 🔌 API Endpoints

### POST /search
**Input:**
```json
{
  "query": "student loan"
}
```

**Output:**
```json
["PM Vidya Lakshmi", "Education Loan Scheme", "Merit Scholarship", "Student Credit Card"]
```

### POST /scheme
**Input:**
```json
{
  "scheme_name": "PM Vidya Lakshmi"
}
```

**Output:**
```json
{
  "summary": "AI-generated summary using fine-tuned BART model...",
  "eligibility": ["Students pursuing higher education", "Family income below threshold"],
  "documents": ["Aadhaar Card", "Income Certificate", "Admission Letter"],
  "link": "https://www.vidyalakshmi.co.in"
}
```

## 🤖 AI Model Details

**Search Model:**
- `sentence-transformers/all-mpnet-base-v2`
- Creates embeddings for semantic search
- Compares query with scheme descriptions

**Summary Model:**
- `Karansymbi/bart-government-scheme-summarizer` (Your fine-tuned model)
- Generates summaries from scheme details
- Input format: "Scheme Name: {name}. Details: {details}. Benefits: {benefits}. Eligibility: {eligibility}."

## 📱 Mobile App Screens

### Search Screen
- Text input for queries
- Search button
- List of top 4 matching schemes
- Touch to navigate to details

### Scheme Detail Screen
- Scheme name (header)
- AI-generated summary
- Eligibility (bullet points)
- Documents required (bullet points)
- Apply link (opens in browser)

## 🎨 UI Features

- **Dark Theme**: Clean, modern dark interface
- **Touch-Friendly**: Large buttons and touch targets
- **Responsive**: Works on all screen sizes
- **Loading States**: Shows progress during API calls
- **Error Handling**: User-friendly error messages

## 🚀 Deployment

### Backend Deployment (Railway/Render)
1. Push code to GitHub
2. Connect to Railway/Render
3. Set environment variables if needed
4. Deploy automatically

### Mobile App Deployment
1. **Expo Go**: Already works with `npm start`
2. **APK Build**: Run `expo build:android`
3. **App Store**: Run `expo build:ios`

## 🔧 Configuration

### Update API URL
In `frontend/services/api.js`, change:
```javascript
const API_BASE_URL = 'http://YOUR_IP:8000';
```

### Dataset Format
Your `generated_summary.csv` should have columns:
- `scheme_name`: Name of the scheme
- `details`: Detailed description
- `benefits`: Benefits provided
- `eligibility`: Eligibility criteria
- `application`: Application process/link
- `documents`: Required documents

## 🧪 Testing

### Test Backend
```bash
cd backend
curl -X POST "http://localhost:8000/search" -H "Content-Type: application/json" -d '{"query": "farmer"}'
```

### Test Frontend
1. Start backend server
2. Start frontend app
3. Search for "student loan"
4. Tap on a scheme to view details

## 🐛 Troubleshooting

**Backend Issues:**
- Ensure Python dependencies are installed
- Check if port 8000 is available
- Verify dataset file exists in `backend/data/`

**Frontend Issues:**
- Update IP address in `api.js`
- Ensure device is on same network
- Check backend is running and accessible

**Model Issues:**
- Internet connection required for first-time model download
- Models are cached locally after first load

## 📄 License

This project is for educational and research purposes."# nlp" 
"# nlp" 
# nlp
