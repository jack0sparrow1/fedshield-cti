// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

import {Script,console} from "forge-std/Script.sol";
import {AuditChain} from "../src/AuditChain.sol";

contract DeployAuditChain is Script {
    function run() external returns (AuditChain) {
        vm.startBroadcast();

        AuditChain auditChain = new AuditChain();

        vm.stopBroadcast();

        console.log(
            "AuditChain deployed at:",
            address(auditChain)
        );

        return auditChain;
    }
}