"""captures and scenes

Revision ID: 0001
Revises:
Create Date: 2026-11-17
"""
import geoalchemy2
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

scene_status = postgresql.ENUM("created", "queued", "processing", "complete", "failed", name="scene_status",
                               create_type=False)


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS postgis")
    scene_status.create(op.get_bind(), checkfirst=True)

    op.create_table(
        "captures",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("device_id", sa.String(64), nullable=False),
        sa.Column("media_key", sa.Text, nullable=False),
        sa.Column("thumbnail_key", sa.Text, nullable=False),
        sa.Column("content_type", sa.String(64), nullable=False),
        sa.Column("size_bytes", sa.Integer, nullable=False),
        sa.Column("location", geoalchemy2.Geometry("POINT", srid=4326, spatial_index=False), nullable=False),
        sa.Column("altitude", sa.Float),
        sa.Column("captured_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("heading", sa.Float, nullable=False),
        sa.Column("pitch", sa.Float),
        sa.Column("roll", sa.Float),
        sa.Column("yaw", sa.Float),
        sa.Column("hash", sa.String(64), nullable=False, unique=True),
        sa.Column("binding_version", sa.Integer, nullable=False, server_default="1"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    )
    op.create_index("ix_captures_device_id", "captures", ["device_id"])
    op.create_index("ix_captures_captured_at", "captures", ["captured_at"])
    # Metre-accurate radius queries cast to geography; index that expression.
    op.execute("CREATE INDEX ix_captures_location_geog ON captures USING gist ((location::geography))")

    op.create_table(
        "scenes",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("center", geoalchemy2.Geometry("POINT", srid=4326, spatial_index=False), nullable=False),
        sa.Column("radius_m", sa.Float, nullable=False),
        sa.Column("time_start", sa.DateTime(timezone=True), nullable=False),
        sa.Column("time_end", sa.DateTime(timezone=True), nullable=False),
        sa.Column("status", scene_status, nullable=False, server_default="created"),
        sa.Column("capture_count", sa.Integer, nullable=False, server_default="0"),
        sa.Column("registered_count", sa.Integer),
        sa.Column("point_count", sa.Integer),
        sa.Column("sub_model_count", sa.Integer),
        sa.Column("recon_options", postgresql.JSONB),
        sa.Column("sparse_ply_key", sa.Text),
        sa.Column("frustums_key", sa.Text),
        sa.Column("summary_key", sa.Text),
        sa.Column("error", sa.Text),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("started_at", sa.DateTime(timezone=True)),
        sa.Column("completed_at", sa.DateTime(timezone=True)),
    )
    op.execute("CREATE INDEX ix_scenes_center_geog ON scenes USING gist ((center::geography))")


def downgrade() -> None:
    op.drop_table("scenes")
    op.drop_table("captures")
    scene_status.drop(op.get_bind(), checkfirst=True)
