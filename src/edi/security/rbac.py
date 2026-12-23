"""Combined RBAC and ABAC document access control policy engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Mapping, Sequence

from .auth import Principal


class Action(str, Enum):
    READ = "document:read"
    WRITE = "document:write"
    DELETE = "document:delete"
    SHARE = "document:share"
    SEARCH = "document:search"
    EXPORT = "document:export"
    ADMIN_AUDIT = "admin:audit"
    ADMIN_COMPLIANCE = "admin:compliance"


class Effect(str, Enum):
    ALLOW = "allow"
    DENY = "deny"


@dataclass(frozen=True)
class Resource:
    """Target document or administrative resource evaluated by policies."""

    resource_type: str  # document | corpus | system
    resource_id: str
    tenant_id: str
    owner_id: str = ""
    department: str = ""
    classification_level: int = 1
    tags: frozenset[str] = frozenset()
    attributes: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class RoleDefinition:
    """Role granting direct permissions and inheriting permissions from parent roles."""

    name: str
    permissions: frozenset[str]
    inherits: frozenset[str] = frozenset()


@dataclass(frozen=True)
class ABACPolicy:
    """Conditional attribute-based policy rule (explicit DENY overrides ALLOW)."""

    policy_id: str
    effect: Effect
    actions: frozenset[str]
    predicate: Callable[[Principal, Resource, Mapping[str, object]], bool]
    description: str = ""


@dataclass(frozen=True)
class AccessDecision:
    """Structured authorization decision with explanation for audit logging."""

    allowed: bool
    effect: Effect
    reason: str
    matched_policies: tuple[str, ...] = ()
    effective_roles: frozenset[str] = frozenset()


def default_roles() -> dict[str, RoleDefinition]:
    """Standard role hierarchy for Enterprise Document Intelligence."""
    return {
        "viewer": RoleDefinition(
            name="viewer",
            permissions=frozenset({Action.READ.value, Action.SEARCH.value}),
        ),
        "editor": RoleDefinition(
            name="editor",
            permissions=frozenset({Action.WRITE.value, Action.SHARE.value}),
            inherits=frozenset({"viewer"}),
        ),
        "compliance_officer": RoleDefinition(
            name="compliance_officer",
            permissions=frozenset({Action.EXPORT.value, Action.ADMIN_AUDIT.value, Action.ADMIN_COMPLIANCE.value}),
            inherits=frozenset({"viewer"}),
        ),
        "tenant_admin": RoleDefinition(
            name="tenant_admin",
            permissions=frozenset({a.value for a in Action}),
            inherits=frozenset({"editor", "compliance_officer"}),
        ),
    }


class AuthorizationError(PermissionError):
    """Raised when ``PolicyEngine.enforce`` rejects an action."""

    def __init__(self, decision: AccessDecision) -> None:
        super().__init__(decision.reason)
        self.decision = decision


class PolicyEngine:
    """Evaluates tenant boundaries, RBAC hierarchy, clearance levels, and ABAC rules."""

    def __init__(
        self,
        roles: Mapping[str, RoleDefinition] | None = None,
        policies: Sequence[ABACPolicy] | None = None,
        *,
        enforce_tenant_isolation: bool = True,
        enforce_clearance: bool = True,
    ) -> None:
        self._roles: dict[str, RoleDefinition] = dict(roles) if roles is not None else default_roles()
        self._policies: list[ABACPolicy] = list(policies or ())
        self.enforce_tenant_isolation = enforce_tenant_isolation
        self.enforce_clearance = enforce_clearance

    def register_role(self, role: RoleDefinition) -> None:
        self._roles[role.name] = role

    def add_policy(self, policy: ABACPolicy) -> None:
        self._policies.append(policy)

    def expand_roles(self, role_names: frozenset[str]) -> frozenset[str]:
        """Expand roles transitively while guarding against inheritance cycles."""
        visited: set[str] = set()
        stack = list(role_names)
        while stack:
            name = stack.pop()
            if name in visited:
                continue
            visited.add(name)
            defn = self._roles.get(name)
            if defn is not None:
                stack.extend(defn.inherits - visited)
        return frozenset(visited)

    def _role_permissions(self, expanded_roles: frozenset[str]) -> frozenset[str]:
        perms: set[str] = set()
        for name in expanded_roles:
            defn = self._roles.get(name)
            if defn is not None:
                perms.update(defn.permissions)
        return frozenset(perms)

    def evaluate(
        self,
        principal: Principal,
        action: Action | str,
        resource: Resource,
        *,
        context: Mapping[str, object] | None = None,
    ) -> AccessDecision:
        act = action.value if isinstance(action, Action) else str(action)
        ctx = context or {}
        expanded = self.expand_roles(principal.roles)

        # 1. Hard tenant isolation boundary
        if self.enforce_tenant_isolation and principal.tenant_id != resource.tenant_id:
            if not principal.has_role("platform_superadmin"):
                return AccessDecision(
                    allowed=False,
                    effect=Effect.DENY,
                    reason=f"Cross-tenant access denied: {principal.tenant_id} != {resource.tenant_id}",
                    effective_roles=expanded,
                )

        # 2. Hard clearance level enforcement
        if self.enforce_clearance and principal.clearance_level < resource.classification_level:
            return AccessDecision(
                allowed=False,
                effect=Effect.DENY,
                reason=(
                    f"Insufficient clearance ({principal.clearance_level} < "
                    f"{resource.classification_level})"
                ),
                effective_roles=expanded,
            )

        # 3. Evaluate ABAC policies (explicit DENY overrides everything)
        abac_allows: list[str] = []
        abac_denies: list[str] = []
        for policy in self._policies:
            if "*" not in policy.actions and act not in policy.actions:
                continue
            if policy.predicate(principal, resource, ctx):
                if policy.effect == Effect.DENY:
                    abac_denies.append(policy.policy_id)
                else:
                    abac_allows.append(policy.policy_id)

        if abac_denies:
            return AccessDecision(
                allowed=False,
                effect=Effect.DENY,
                reason=f"Explicitly denied by ABAC policies: {', '.join(abac_denies)}",
                matched_policies=tuple(abac_denies),
                effective_roles=expanded,
            )

        if abac_allows:
            return AccessDecision(
                allowed=True,
                effect=Effect.ALLOW,
                reason=f"Allowed by ABAC policies: {', '.join(abac_allows)}",
                matched_policies=tuple(abac_allows),
                effective_roles=expanded,
            )

        # 4. Document owner shortcut for read/write/share
        if resource.owner_id and resource.owner_id == principal.subject_id:
            if act in {Action.READ.value, Action.WRITE.value, Action.SHARE.value, Action.SEARCH.value}:
                return AccessDecision(
                    allowed=True,
                    effect=Effect.ALLOW,
                    reason="Allowed as resource owner",
                    effective_roles=expanded,
                )

        # 5. RBAC role permission grant
        perms = self._role_permissions(expanded)
        if "*" in perms or act in perms:
            return AccessDecision(
                allowed=True,
                effect=Effect.ALLOW,
                reason=f"Allowed by RBAC permission '{act}'",
                effective_roles=expanded,
            )

        return AccessDecision(
            allowed=False,
            effect=Effect.DENY,
            reason=f"No RBAC or ABAC rule grants '{act}' to principal '{principal.subject_id}'",
            effective_roles=expanded,
        )

    def enforce(
        self,
        principal: Principal,
        action: Action | str,
        resource: Resource,
        *,
        context: Mapping[str, object] | None = None,
    ) -> AccessDecision:
        decision = self.evaluate(principal, action, resource, context=context)
        if not decision.allowed:
            raise AuthorizationError(decision)
        return decision

    def filter_resources(
        self,
        principal: Principal,
        action: Action | str,
        resources: Sequence[Resource],
    ) -> list[Resource]:
        """Return only resources the principal is authorized to access."""
        return [r for r in resources if self.evaluate(principal, action, r).allowed]


def build_department_isolation_policy() -> ABACPolicy:
    """Example ABAC policy denying non-admin access to restricted cross-department records."""

    def _predicate(principal: Principal, resource: Resource, _ctx: Mapping[str, object]) -> bool:
        if "dept_restricted" not in resource.tags:
            return False
        if "tenant_admin" in principal.roles or "compliance_officer" in principal.roles:
            return False
        return bool(resource.department and principal.department != resource.department)

    return ABACPolicy(
        policy_id="deny_cross_dept_restricted",
        effect=Effect.DENY,
        actions=frozenset({"*"}),
        predicate=_predicate,
        description="Blocks cross-department reads/writes on dept_restricted documents.",
    )
