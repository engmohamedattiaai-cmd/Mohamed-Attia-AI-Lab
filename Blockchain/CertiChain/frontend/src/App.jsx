
import { useState, useEffect } from "react";
import { QRCodeCanvas } from "qrcode.react";
import SHA256 from "crypto-js/sha256";
import "./App.css";
import { connectContract } from "./contract";

// Generate SHA-256 Certificate Hash
function generateCertificateHash(id, student, course) {
  const certificateData = [
    "CertiChain",
    String(id),
    student.trim(),
    course.trim(),
  ].join("|");

  return SHA256(certificateData).toString();
}

function App() {
  const [activePage, setActivePage] = useState("Dashboard");
  const [walletAddress, setWalletAddress] = useState("");
  const [contract, setContract] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [success, setSuccess] = useState("");

  // Dashboard Statistics
  const [totalCertificates, setTotalCertificates] = useState(0);
  const [verifiedCertificates, setVerifiedCertificates] = useState(0);
  const [revokedCertificates, setRevokedCertificates] = useState(0);

  // Issue Certificate
  const [studentName, setStudentName] = useState("");
  const [courseName, setCourseName] = useState("");
  const [certificateHash, setCertificateHash] = useState("");
  const [transactionHash, setTransactionHash] = useState("");
  const [certificateId, setCertificateId] = useState("");

  // Verify Certificate
  const [verifyId, setVerifyId] = useState("");
  const [verifyResult, setVerifyResult] = useState("");

  // Revoke Certificate
  const [revokeId, setRevokeId] = useState("");
  const [revokeTransaction, setRevokeTransaction] = useState("");

  // Certificate Details
  const [detailsId, setDetailsId] = useState("");
  const [certificateDetails, setCertificateDetails] = useState(null);

  // Tampering Detection
  const [testStudentName, setTestStudentName] = useState("");
  const [testCourseName, setTestCourseName] = useState("");
  const [tamperingResult, setTamperingResult] = useState("");

  const menuItems = [
    "Dashboard",
    "Issue Certificate",
    "Verify Certificate",
    "Revoke Certificate",
    "Certificate Details",
  ];

  // Read Certificate ID from QR URL
  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const urlCertificateId = params.get("certificateId");

    if (urlCertificateId && /^[0-9]+$/.test(urlCertificateId)) {
      setDetailsId(urlCertificateId);
      setActivePage("Certificate Details");
    }
  }, []);

  // Load Dashboard Statistics
  async function loadDashboardStats(contractInstance) {
    try {
      const count = await contractInstance.certificateCount();
      const total = Number(count);

      let verified = 0;
      let revoked = 0;

      for (let id = 1; id <= total; id++) {
        const certificate = await contractInstance.getCertificate(id);

        if (certificate[5]) {
          revoked++;
        } else {
          verified++;
        }
      }

      setTotalCertificates(total);
      setVerifiedCertificates(verified);
      setRevokedCertificates(revoked);
    } catch (err) {
      console.error("Failed to load dashboard statistics:", err);
    }
  }

  // Load Certificate Details
  async function loadCertificateDetails(contractInstance, id) {
    const certificate = await contractInstance.getCertificate(BigInt(id));

    const storedHash = certificate[3];

    const calculatedHash = generateCertificateHash(
      certificate[0].toString(),
      certificate[1],
      certificate[2]
    );

    const details = {
      id: certificate[0].toString(),
      studentName: certificate[1],
      courseName: certificate[2],
      certificateHash: storedHash,
      calculatedHash,
      hashIntegrity:
        storedHash.toLowerCase() === calculatedHash.toLowerCase(),
      issueDate: new Date(
        Number(certificate[4]) * 1000
      ).toLocaleString(),
      isRevoked: certificate[5],
    };

    setCertificateDetails(details);

    // Reset tampering test with original blockchain data
    setTestStudentName(certificate[1]);
    setTestCourseName(certificate[2]);
    setTamperingResult("");

    return details;
  }

  // Connect Wallet
  async function handleConnectWallet() {
    try {
      setLoading(true);
      setError("");
      setSuccess("");

      const result = await connectContract();

      setWalletAddress(result.address);
      setContract(result.contract);

      await loadDashboardStats(result.contract);

      const params = new URLSearchParams(window.location.search);
      const urlCertificateId = params.get("certificateId");

      if (urlCertificateId && /^[0-9]+$/.test(urlCertificateId)) {
        await loadCertificateDetails(
          result.contract,
          urlCertificateId
        );

        setActivePage("Certificate Details");
        setSuccess("Certificate loaded from QR Code successfully!");
      } else {
        setSuccess("Wallet connected successfully!");
      }
    } catch (err) {
      setError(
        err.reason ||
        err.shortMessage ||
        err.message ||
        "Connection failed"
      );
    } finally {
      setLoading(false);
    }
  }

  // Issue Certificate with Automatic SHA-256
  async function handleIssueCertificate(e) {
    e.preventDefault();

    if (!contract) {
      setError("Please connect your wallet first.");
      return;
    }

    if (!studentName.trim() || !courseName.trim()) {
      setError("Please enter Student Name and Course Name.");
      return;
    }

    try {
      setLoading(true);
      setError("");
      setSuccess("");
      setTransactionHash("");
      setCertificateId("");
      setCertificateHash("");

      const currentCount = await contract.certificateCount();
      const nextId = Number(currentCount) + 1;

      const generatedHash = generateCertificateHash(
        nextId,
        studentName,
        courseName
      );

      setCertificateHash(generatedHash);

      setSuccess(
        "SHA-256 generated. Submitting certificate to Blockchain..."
      );

      const tx = await contract.issueCertificate(
        studentName.trim(),
        courseName.trim(),
        generatedHash
      );

      const receipt = await tx.wait();

      const updatedCount = await contract.certificateCount();

      setCertificateId(updatedCount.toString());
      setTransactionHash(receipt.hash);

      await loadDashboardStats(contract);

      setSuccess(
        "Certificate issued successfully! SHA-256 hash stored on Blockchain."
      );

      setStudentName("");
      setCourseName("");
    } catch (err) {
      setError(
        err.shortMessage ||
        err.reason ||
        err.message ||
        "Failed to issue certificate."
      );
    } finally {
      setLoading(false);
    }
  }

  // Verify Certificate
  async function handleVerifyCertificate(e) {
    e.preventDefault();

    if (!contract) {
      setError("Please connect your wallet first.");
      return;
    }

    if (!verifyId.trim() || !/^[0-9]+$/.test(verifyId.trim())) {
      setError("Please enter a valid Certificate ID.");
      return;
    }

    try {
      setLoading(true);
      setError("");
      setSuccess("");
      setVerifyResult("");

      const id = BigInt(verifyId.trim());
      const isValid = await contract.verifyCertificate(id);

      if (isValid) {
        setVerifyResult("valid");
        setSuccess("Certificate is valid and has not been revoked.");
      } else {
        setVerifyResult("revoked");
        setError("This certificate has been revoked.");
      }
    } catch (err) {
      setVerifyResult("not-found");
      setError(
        err.reason ||
        err.shortMessage ||
        "Certificate does not exist."
      );
    } finally {
      setLoading(false);
    }
  }

  // Revoke Certificate
  async function handleRevokeCertificate(e) {
    e.preventDefault();

    if (!contract) {
      setError("Please connect your wallet first.");
      return;
    }

    if (!revokeId.trim() || !/^[0-9]+$/.test(revokeId.trim())) {
      setError("Please enter a valid Certificate ID.");
      return;
    }

    try {
      setLoading(true);
      setError("");
      setSuccess("");
      setRevokeTransaction("");

      const id = BigInt(revokeId.trim());
      const certificate = await contract.getCertificate(id);

      if (certificate[5]) {
        setError("This certificate is already revoked.");
        return;
      }

      const tx = await contract.revokeCertificate(id);

      setSuccess(
        "Transaction submitted. Waiting for blockchain confirmation..."
      );

      const receipt = await tx.wait();

      setRevokeTransaction(receipt.hash);

      await loadDashboardStats(contract);

      if (
        certificateDetails &&
        certificateDetails.id === revokeId.trim()
      ) {
        await loadCertificateDetails(contract, revokeId.trim());
      }

      setSuccess("Certificate revoked successfully on the Blockchain!");
      setRevokeId("");
    } catch (err) {
      setError(
        err.reason ||
        err.shortMessage ||
        err.message ||
        "Failed to revoke certificate."
      );
    } finally {
      setLoading(false);
    }
  }

  // Get Certificate Details
  async function handleGetCertificateDetails(e) {
    e.preventDefault();

    if (!contract) {
      setError("Please connect your wallet first.");
      return;
    }

    if (!detailsId.trim() || !/^[0-9]+$/.test(detailsId.trim())) {
      setError("Please enter a valid Certificate ID.");
      return;
    }

    try {
      setLoading(true);
      setError("");
      setSuccess("");
      setCertificateDetails(null);
      setTamperingResult("");

      await loadCertificateDetails(contract, detailsId.trim());

      setSuccess("Certificate details loaded successfully!");
    } catch (err) {
      setError(
        err.reason ||
        err.shortMessage ||
        "Certificate does not exist."
      );
    } finally {
      setLoading(false);
    }
  }

  // Simulate Certificate Tampering
  function handleTamperingTest() {
    if (!certificateDetails) {
      setError("Load a certificate first.");
      return;
    }

    if (!testStudentName.trim() || !testCourseName.trim()) {
      setError("Test fields cannot be empty.");
      return;
    }

    setError("");
    setSuccess("");

    const testHash = generateCertificateHash(
      certificateDetails.id,
      testStudentName,
      testCourseName
    );

    const originalHash = certificateDetails.certificateHash;

    if (testHash.toLowerCase() === originalHash.toLowerCase()) {
      setTamperingResult("authentic");
    } else {
      setTamperingResult("tampered");
    }
  }

  // Reset Tampering Test
  function handleResetTampering() {
    if (!certificateDetails) return;

    setTestStudentName(certificateDetails.studentName);
    setTestCourseName(certificateDetails.courseName);
    setTamperingResult("");
    setError("");
    setSuccess("Tampering test has been reset.");
  }

  // Download QR Code
  function downloadQRCode() {
    const canvas = document.getElementById("certificate-qr-code");

    if (!canvas || !certificateDetails) {
      setError("QR Code is not available.");
      return;
    }

    const pngUrl = canvas.toDataURL("image/png");

    const downloadLink = document.createElement("a");
    downloadLink.href = pngUrl;
    downloadLink.download =
      `CertiChain-Certificate-${certificateDetails.id}.png`;

    downloadLink.click();
  }

  // QR Code URL
  const qrCodeUrl = certificateDetails
    ? `${window.location.origin}/?certificateId=${certificateDetails.id}`
    : "";

  return (
    <div className="app">
      <aside className="sidebar">
        <h2>🔗 CertiChain</h2>
        <p className="subtitle">Certificate Verification</p>

        <nav>
          {menuItems.map((item) => (
            <button
              key={item}
              className={activePage === item ? "active" : ""}
              onClick={() => {
                setActivePage(item);
                setError("");
                setSuccess("");
                setVerifyResult("");
                setRevokeTransaction("");
                setCertificateDetails(null);
                setTamperingResult("");
              }}
            >
              {item}
            </button>
          ))}
        </nav>

        <div className="wallet">
          <span>●</span> Ganache Network
        </div>
      </aside>

      <main className="main">
        <header>
          <div>
            <h1>{activePage}</h1>
            <p>Blockchain-Based Academic Certificate Platform</p>
          </div>

          <button
            className="connect"
            onClick={handleConnectWallet}
            disabled={loading}
          >
            {loading
              ? "Processing..."
              : walletAddress
              ? `${walletAddress.slice(0, 6)}...${walletAddress.slice(-4)}`
              : "Connect Wallet"}
          </button>
        </header>

        {error && <p className="error">{error}</p>}
        {success && <p className="success">{success}</p>}

        {walletAddress && (
          <p className="success">
            Wallet Connected Successfully: {walletAddress}
          </p>
        )}

        {/* Dashboard */}
        {activePage === "Dashboard" && (
          <>
            <div className="welcome">
              <h2>Welcome to CertiChain 👋</h2>
              <p>
                Securely issue, verify and manage academic certificates
                using Blockchain Technology.
              </p>
            </div>

            <div className="cards">
              <div className="card">
                <h3>Total Certificates</h3>
                <h2>{totalCertificates}</h2>
              </div>

              <div className="card">
                <h3>Verified Certificates</h3>
                <h2>{verifiedCertificates}</h2>
              </div>

              <div className="card">
                <h3>Revoked Certificates</h3>
                <h2>{revokedCertificates}</h2>
              </div>
            </div>

            {!walletAddress && (
              <p className="success">
                Connect your wallet to load live Blockchain statistics.
              </p>
            )}
          </>
        )}

        {/* Issue Certificate */}
        {activePage === "Issue Certificate" && (
          <section className="panel">
            <h2>Issue New Certificate</h2>

            <p>
              SHA-256 Certificate Hash will be generated automatically
              from the certificate information.
            </p>

            <form onSubmit={handleIssueCertificate}>
              <input
                placeholder="Student Name"
                value={studentName}
                onChange={(e) => setStudentName(e.target.value)}
              />

              <input
                placeholder="Course Name"
                value={courseName}
                onChange={(e) => setCourseName(e.target.value)}
              />

              <button
                className="primary"
                type="submit"
                disabled={loading}
              >
                {loading
                  ? "Issuing..."
                  : "Generate Hash & Issue Certificate"}
              </button>
            </form>

            {certificateId && (
              <p className="success">
                Certificate ID: {certificateId}
              </p>
            )}

            {certificateHash && (
              <div className="hash-box">
                <strong>Generated SHA-256 Hash</strong>
                <p>{certificateHash}</p>
              </div>
            )}

            {transactionHash && (
              <p className="success">
                Transaction Hash: {transactionHash}
              </p>
            )}
          </section>
        )}

        {/* Verify Certificate */}
        {activePage === "Verify Certificate" && (
          <section className="panel">
            <h2>Verify Certificate</h2>

            <form onSubmit={handleVerifyCertificate}>
              <input
                type="number"
                min="1"
                placeholder="Enter Certificate ID"
                value={verifyId}
                onChange={(e) => {
                  setVerifyId(e.target.value);
                  setVerifyResult("");
                  setError("");
                  setSuccess("");
                }}
              />

              <button
                className="primary"
                type="submit"
                disabled={loading}
              >
                {loading ? "Verifying..." : "Verify"}
              </button>
            </form>

            {verifyResult === "valid" && (
              <p className="success">
                ✓ Certificate is Valid!
              </p>
            )}

            {verifyResult === "revoked" && (
              <p className="error">
                ✗ Certificate has been Revoked.
              </p>
            )}

            {verifyResult === "not-found" && (
              <p className="error">
                ✗ Certificate Not Found.
              </p>
            )}
          </section>
        )}

        {/* Revoke Certificate */}
        {activePage === "Revoke Certificate" && (
          <section className="panel">
            <h2>Revoke Certificate</h2>

            <form onSubmit={handleRevokeCertificate}>
              <input
                type="number"
                min="1"
                placeholder="Enter Certificate ID"
                value={revokeId}
                onChange={(e) => {
                  setRevokeId(e.target.value);
                  setError("");
                  setSuccess("");
                  setRevokeTransaction("");
                }}
              />

              <button
                className="danger"
                type="submit"
                disabled={loading}
              >
                {loading ? "Revoking..." : "Revoke Certificate"}
              </button>
            </form>

            {revokeTransaction && (
              <p className="success">
                Transaction Hash: {revokeTransaction}
              </p>
            )}
          </section>
        )}

        {/* Certificate Details */}
        {activePage === "Certificate Details" && (
          <section className="panel">
            <h2>Certificate Details</h2>

            <p>
              Enter a Certificate ID to retrieve its information
              directly from the Blockchain.
            </p>

            <form onSubmit={handleGetCertificateDetails}>
              <input
                type="number"
                min="1"
                placeholder="Enter Certificate ID"
                value={detailsId}
                onChange={(e) => {
                  setDetailsId(e.target.value);
                  setCertificateDetails(null);
                  setTamperingResult("");
                  setError("");
                  setSuccess("");
                }}
              />

              <button
                className="primary"
                type="submit"
                disabled={loading}
              >
                {loading ? "Loading..." : "Get Certificate Details"}
              </button>
            </form>

            {certificateDetails && (
              <div className="certificate-details">
                <h2>Certificate Information</h2>

                <div className="details-grid">
                  <div className="detail-item">
                    <span>Certificate ID</span>
                    <strong>{certificateDetails.id}</strong>
                  </div>

                  <div className="detail-item">
                    <span>Student Name</span>
                    <strong>{certificateDetails.studentName}</strong>
                  </div>

                  <div className="detail-item">
                    <span>Course Name</span>
                    <strong>{certificateDetails.courseName}</strong>
                  </div>

                  <div className="detail-item">
                    <span>Issue Date</span>
                    <strong>{certificateDetails.issueDate}</strong>
                  </div>

                  <div className="detail-item full-width">
                    <span>Stored Certificate Hash (Blockchain)</span>
                    <strong className="hash-value">
                      {certificateDetails.certificateHash}
                    </strong>
                  </div>

                  <div className="detail-item full-width">
                    <span>Recalculated SHA-256 Hash</span>
                    <strong className="hash-value">
                      {certificateDetails.calculatedHash}
                    </strong>
                  </div>

                  <div className="detail-item full-width">
                    <span>Hash Integrity</span>

                    <strong
                      className={
                        certificateDetails.hashIntegrity
                          ? "status-active"
                          : "status-revoked"
                      }
                    >
                      {certificateDetails.hashIntegrity
                        ? "✓ Integrity Verified - Data is Authentic"
                        : "✗ Hash Mismatch - Integrity Check Failed"}
                    </strong>
                  </div>

                  <div className="detail-item full-width">
                    <span>Certificate Status</span>

                    <strong
                      className={
                        certificateDetails.isRevoked
                          ? "status-revoked"
                          : "status-active"
                      }
                    >
                      {certificateDetails.isRevoked
                        ? "Revoked"
                        : "Active - Verified"}
                    </strong>
                  </div>
                </div>

                {/* Tampering Detection */}
                <div className="tampering-section">
                  <h3>🛡️ Tampering Detection Test</h3>

                  <p>
                    Modify the test data below to simulate certificate
                    tampering. Original Blockchain data will not change.
                  </p>

                  <label>Test Student Name</label>
                  <input
                    type="text"
                    value={testStudentName}
                    onChange={(e) => {
                      setTestStudentName(e.target.value);
                      setTamperingResult("");
                    }}
                  />

                  <label>Test Course Name</label>
                  <input
                    type="text"
                    value={testCourseName}
                    onChange={(e) => {
                      setTestCourseName(e.target.value);
                      setTamperingResult("");
                    }}
                  />

                  <div className="tampering-buttons">
                    <button
                      className="danger"
                      type="button"
                      onClick={handleTamperingTest}
                    >
                      Simulate Tampering
                    </button>

                    <button
                      className="primary"
                      type="button"
                      onClick={handleResetTampering}
                    >
                      Reset Test
                    </button>
                  </div>

                  {tamperingResult === "authentic" && (
                    <div className="success tampering-result">
                      ✓ Authentic Data - Hash Matches Blockchain!
                    </div>
                  )}

                  {tamperingResult === "tampered" && (
                    <div className="error tampering-result">
                      ✗ TAMPERING DETECTED!
                      <p>
                        The modified certificate data does not match
                        the original Blockchain Hash.
                      </p>
                    </div>
                  )}
                </div>

                {/* QR Code */}
                <div className="qr-section">
                  <h3>Certificate QR Code</h3>

                  <p>
                    Scan this QR Code to open this certificate.
                  </p>

                  <QRCodeCanvas
                    id="certificate-qr-code"
                    value={qrCodeUrl}
                    size={220}
                    level="H"
                    includeMargin={true}
                  />

                  <button
                    className="primary"
                    type="button"
                    onClick={downloadQRCode}
                  >
                    Download QR Code
                  </button>
                </div>
              </div>
            )}
          </section>
        )}
      </main>
    </div>
  );
}

export default App;
