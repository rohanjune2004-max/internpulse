import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App";
import { getSession } from "./api";
import "./styles.css";

const root = ReactDOM.createRoot(document.getElementById("root")!);
root.render(<p style={{ padding: 24 }}>Starting InternPulse... (the server can take a minute to wake)</p>);

getSession()
  .then(() =>
    root.render(
      <React.StrictMode>
        <App />
      </React.StrictMode>
    )
  )
  .catch(() => root.render(<p style={{ padding: 24 }}>Couldn't reach the server. Please reload.</p>));
