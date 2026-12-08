import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App";
import { getSession } from "./api";
import { withRetry, WakeNotice } from "./wake";
import "./styles.css";

const root = ReactDOM.createRoot(document.getElementById("root")!);

function start() {
  root.render(
    <main className="boot">
      <WakeNotice />
    </main>
  );
  withRetry((signal) => getSession(signal))
    .then(() =>
      root.render(
        <React.StrictMode>
          <App />
        </React.StrictMode>
      )
    )
    .catch(() =>
      root.render(
        <main className="boot">
          <div className="empty-state" role="alert">
            <p>We couldn't reach the server.</p>
            <button type="button" className="btn btn-primary" onClick={start}>Try again</button>
          </div>
        </main>
      )
    );
}

start();
