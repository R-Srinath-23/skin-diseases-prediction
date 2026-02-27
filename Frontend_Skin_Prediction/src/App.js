// App.js
import React from "react";
import { BrowserRouter as Router, Routes, Route, Navigate } from "react-router-dom";
import Login from "./Login.js";
import SignUp from "./SignUp.js";
import Mainpage from "./Mainpage.js";
import History from "./History.js";

function App() {
  return (
    <Router>
      <Routes>
        {/* Default redirect to Login */}
        <Route path="/" element={<Navigate to="/login" />} />

        {/* Auth Pages */}
        <Route path="/signup" element={<SignUp />} />
        <Route path="/login" element={<Login />} />

        {/* Main and History Pages */}
        <Route path="/mainpage" element={<Mainpage />} />
        <Route path="/history" element={<History />} />
      </Routes>
    </Router>
  );
}

export default App;
