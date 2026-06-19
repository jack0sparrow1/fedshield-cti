// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

/**
 * @title AuditChain
 * @notice Stores verifiable aggregation commitments for each federated learning round.
 *         Only hashes are stored on-chain; no model weights or client data.
 */
contract AuditChain {
    struct RoundCommit {
        uint256 roundId;
        bytes32 commitmentHash;
        uint256 timestamp;
        bool exists;
    }

    mapping(uint256 => RoundCommit) private rounds;

    event RoundCommitted(
        uint256 indexed roundId,
        bytes32 indexed commitmentHash,
        uint256 timestamp
    );

    /**
     * @notice Store commitment for a federated learning round.
     * @param roundId Training round number.
     * @param commitmentHash Hash generated from aggregation outputs.
     */
    function commitRound(
        uint256 roundId,
        bytes32 commitmentHash
    ) external {
        require(!rounds[roundId].exists, "Round already committed");

        rounds[roundId] = RoundCommit({
            roundId: roundId,
            commitmentHash: commitmentHash,
            timestamp: block.timestamp,
            exists: true
        });

        emit RoundCommitted(
            roundId,
            commitmentHash,
            block.timestamp
        );
    }

    /**
     * @notice Verify whether a commitment hash matches a stored round.
     * @param roundId Training round number.
     * @param commitmentHash Hash to verify.
     * @return True if hash matches stored value.
     */
    function verifyRound(
        uint256 roundId,
        bytes32 commitmentHash
    ) external view returns (bool) {
        require(rounds[roundId].exists, "Round not found");

        return rounds[roundId].commitmentHash == commitmentHash;
    }

    /**
     * @notice Retrieve stored audit information for a round.
     * @param roundId Training round number.
     * @return storedRoundId Round identifier.
     * @return commitmentHash Stored commitment hash.
     * @return timestamp Block timestamp of commitment.
     */
    function getRound(
        uint256 roundId
    )
        external
        view
        returns (
            uint256 storedRoundId,
            bytes32 commitmentHash,
            uint256 timestamp
        )
    {
        require(rounds[roundId].exists, "Round not found");

        RoundCommit memory round = rounds[roundId];

        return (
            round.roundId,
            round.commitmentHash,
            round.timestamp
        );
    }
}