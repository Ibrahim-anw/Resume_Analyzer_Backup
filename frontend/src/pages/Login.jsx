
import React, { useState } from "react";
import "./Login.css";
import { BACKEND_URL } from "../config";

function Login() {
  const [formData, setFormData] = useState({
    email: "",
    password: ""
  });

  const [message, setMessage] = useState("");
  const [loading, setLoading] = useState(false);
  const [messageType, setMessageType] = useState("");

  const handleChange = (e) => {
    setFormData({
      ...formData,
      [e.target.name]: e.target.value
    });
  };

  const handleSubmit = async (e) => {
    e.preventDefault();

    setMessage("Logging in...");
    setMessageType("info");
    setLoading(true);

    try {
      const response = await fetch(`${BACKEND_URL}/login`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json"
        },
        credentials: "include",
        body: JSON.stringify(formData)
      });

      const data = await response.json();

      if (response.ok) {
        setMessage("Login successful!");
        setMessageType("success");

        window.location.href = "/";
      } else {
        setMessage(data.error || "Login failed. Please try again.");
        setMessageType("error");
      }
    } catch (error) {
      setMessage("Server connection failed. Please try again.");
      setMessageType("error");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="login-container">
      <form className="login-form" onSubmit={handleSubmit}>
        <h1>Welcome back</h1>

        <p>
          Log in to your Resume Analyzer account.
        </p>

        <label htmlFor="login-email">
          Email address
        </label>

        <input
          id="login-email"
          type="email"
          name="email"
          placeholder="you@example.com"
          value={formData.email}
          onChange={handleChange}
          autoComplete="email"
          required
        />

        <label htmlFor="login-password">
          Password
        </label>

        <input
          id="login-password"
          type="password"
          name="password"
          placeholder="Enter your password"
          value={formData.password}
          onChange={handleChange}
          autoComplete="current-password"
          required
        />

        <button type="submit" disabled={loading}>
          {loading ? "Please wait..." : "Log in"}
        </button>

        {message && (
          <div
            className={`login-message ${messageType}`}
            role="status"
            aria-live="polite"
          >
            {message}
          </div>
        )}

        <p className="register-text">
          Don't have an account?{" "}
          <a href="/register">Register</a>
        </p>
      </form>
    </div>
  );
}

export default Login;
