import { createRoot } from 'react-dom/client';
import App from './App';
import './styles.css';
import './foundation.css';
import './motion.css';
import './surveillance.css';
import './appearance.css';
import './timeline.css';

const root = document.getElementById('root');
if (!root) throw new Error('Application root element is missing');
createRoot(root).render(<App />);
if (import.meta.env.VITE_ECHO_V2 === '1') void import('./echo/echo.css');
