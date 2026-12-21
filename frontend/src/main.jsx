import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './index.css'
import App from './App.jsx'
import { TerminologyProvider } from './context/TerminologyContext.jsx'

createRoot(document.getElementById('root')).render(
  <StrictMode>
    <TerminologyProvider>
      <App />
    </TerminologyProvider>
  </StrictMode>,
)
