// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

contract CertificateVerification {

    address public admin;

    struct Certificate {
        uint256 id;
        string studentName;
        string courseName;
        string certificateHash;
        uint256 issueDate;
        bool isRevoked;
    }

    mapping(uint256 => Certificate) public certificates;

    uint256 public certificateCount;

    constructor() {
        admin = msg.sender;
    }

    modifier onlyAdmin() {
        require(msg.sender == admin, "Only admin can perform this action");
        _;
    }

    // Issue a new certificate
    function issueCertificate(
        string memory _studentName,
        string memory _courseName,
        string memory _certificateHash
    ) public onlyAdmin {

        certificateCount++;

        certificates[certificateCount] = Certificate(
            certificateCount,
            _studentName,
            _courseName,
            _certificateHash,
            block.timestamp,
            false
        );
    }

    // Verify certificate
    function verifyCertificate(uint256 _id)
        public
        view
        returns (bool)
    {
        require(_id > 0 && _id <= certificateCount, "Certificate does not exist");

        return !certificates[_id].isRevoked;
    }

    // Revoke certificate
    function revokeCertificate(uint256 _id) public onlyAdmin {
        require(_id > 0 && _id <= certificateCount, "Certificate does not exist");
        require(!certificates[_id].isRevoked, "Already revoked");

        certificates[_id].isRevoked = true;
    }

    // Get certificate details
    function getCertificate(uint256 _id)
        public
        view
        returns (
            uint256,
            string memory,
            string memory,
            string memory,
            uint256,
            bool
        )
    {
        require(_id > 0 && _id <= certificateCount, "Certificate does not exist");

        Certificate memory cert = certificates[_id];

        return (
            cert.id,
            cert.studentName,
            cert.courseName,
            cert.certificateHash,
            cert.issueDate,
            cert.isRevoked
        );
    }
}