"""User, Role, and Permission management schemas."""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict, EmailStr, Field


class PermissionRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    description: str


class RoleCreate(BaseModel):
    name: str = Field(min_length=2, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")
    description: str = Field(default="", max_length=255)
    permission_names: list[str] = Field(default_factory=list)


class RoleUpdate(BaseModel):
    description: Optional[str] = Field(default=None, max_length=255)
    permission_names: Optional[list[str]] = None


class RoleRead(BaseModel):
    id: int
    name: str
    description: str
    is_system: bool
    permissions: list[str]


class UserCreate(BaseModel):
    username: str = Field(min_length=3, max_length=64, pattern=r"^[a-zA-Z0-9_.-]+$")
    email: EmailStr
    password: str = Field(min_length=10, max_length=128)
    full_name: Optional[str] = Field(default=None, max_length=150)
    is_active: bool = True
    is_verified: bool = False
    role_names: list[str] = Field(default_factory=lambda: ["Viewer"])
    allowed_sites: Optional[list[str]] = None


class UserUpdate(BaseModel):
    email: Optional[EmailStr] = None
    full_name: Optional[str] = Field(default=None, max_length=150)
    is_active: Optional[bool] = None
    is_verified: Optional[bool] = None
    allowed_sites: Optional[list[str]] = None


class UserRoleAssignRequest(BaseModel):
    role_names: list[str] = Field(min_length=1)


class UserRead(BaseModel):
    id: int
    username: str
    email: str
    full_name: Optional[str] = None
    is_active: bool
    is_verified: bool
    mfa_enabled: bool
    roles: list[str]
    allowed_sites: Optional[list[str]] = None
    created_at: datetime
    updated_at: datetime
    last_login_at: Optional[datetime] = None
