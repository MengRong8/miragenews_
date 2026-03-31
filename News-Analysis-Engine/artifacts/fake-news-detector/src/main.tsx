import { createRoot } from "react-dom/client";
import { setBaseUrl } from "@workspace/api-client-react";
import App from "./App";
import "./index.css";

// 設置 API 基礎 URL - 連接到實際的後端 API
const API_BASE_URL = import.meta.env.VITE_API_URL || "http://localhost:5000";
setBaseUrl(API_BASE_URL);

console.log(`[API Client] Configured to use: ${API_BASE_URL}`);

createRoot(document.getElementById("root")!).render(<App />);
