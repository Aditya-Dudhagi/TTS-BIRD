"""Database schema models and metadata abstractions."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ColumnMetadata(BaseModel):
    """Metadata describing a single database column."""
    name: str
    data_type: str = "VARCHAR"
    is_primary_key: bool = False
    is_foreign_key: bool = False
    foreign_key_to: Optional[str] = None  # Format: "target_table.target_column"
    description: Optional[str] = None
    sample_values: List[str] = Field(default_factory=list)

    def to_representation(self) -> str:
        """Formatted representation for LLM context and neural encoders."""
        parts = [f"{self.name} {self.data_type}"]
        if self.is_primary_key:
            parts.append("PRIMARY KEY")
        if self.is_foreign_key and self.foreign_key_to:
            parts.append(f"REFERENCES {self.foreign_key_to}")
        if self.description:
            parts.append(f"-- {self.description}")
        return " ".join(parts)


class ForeignKeyRelation(BaseModel):
    """Foreign key link between two database tables."""
    from_table: str
    from_column: str
    to_table: str
    to_column: str
    constraint_name: Optional[str] = None

    def canonical_pair(self) -> tuple[str, str]:
        """Undirected representation of the connected tables."""
        return tuple(sorted([self.from_table, self.to_table]))  # type: ignore


class TableMetadata(BaseModel):
    """Metadata describing a database table."""
    name: str
    description: Optional[str] = None
    columns: List[ColumnMetadata] = Field(default_factory=list)

    @property
    def primary_keys(self) -> List[str]:
        return [c.name for c in self.columns if c.is_primary_key]

    @property
    def column_names(self) -> List[str]:
        return [c.name for c in self.columns]

    def get_column(self, name: str) -> Optional[ColumnMetadata]:
        for c in self.columns:
            if c.name.lower() == name.lower():
                return c
        return None

    def to_document_text(self, include_samples: bool = False) -> str:
        """Rich text serialization optimized for BM25 and Dense Bi-Encoder embeddings."""
        lines = [f"Table: {self.name}"]
        if self.description:
            lines.append(f"Description: {self.description}")
        
        col_strs = []
        for col in self.columns:
            col_desc = f"{col.name} ({col.data_type})"
            if col.description:
                col_desc += f": {col.description}"
            if include_samples and col.sample_values:
                col_desc += f" [samples: {', '.join(col.sample_values[:3])}]"
            col_strs.append(col_desc)
        
        lines.append(f"Columns: {'; '.join(col_strs)}")
        return "\n".join(lines)

    def to_ddl(self) -> str:
        """Generates standard SQL CREATE TABLE DDL."""
        col_defs = []
        for col in self.columns:
            line = f"  {col.name} {col.data_type}"
            if col.is_primary_key:
                line += " PRIMARY KEY"
            if col.description:
                line += f" /* {col.description} */"
            col_defs.append(line)
        body = ",\n".join(col_defs)
        return f"CREATE TABLE {self.name} (\n{body}\n);"


class DatabaseSchema(BaseModel):
    """Complete enterprise database schema representation."""
    db_id: str
    description: Optional[str] = None
    tables: Dict[str, TableMetadata] = Field(default_factory=dict)
    foreign_keys: List[ForeignKeyRelation] = Field(default_factory=list)

    def get_table(self, name: str) -> Optional[TableMetadata]:
        return self.tables.get(name)

    def table_names(self) -> List[str]:
        return list(self.tables.keys())

    def get_fk_neighbors(self, table_name: str) -> List[tuple[str, ForeignKeyRelation]]:
        """Finds all tables connected via foreign key (both outgoing and incoming)."""
        neighbors = []
        for fk in self.foreign_keys:
            if fk.from_table.lower() == table_name.lower():
                neighbors.append((fk.to_table, fk))
            elif fk.to_table.lower() == table_name.lower():
                neighbors.append((fk.from_table, fk))
        return neighbors

    def filter_schema(self, table_names: List[str]) -> "DatabaseSchema":
        """Creates a pruned sub-schema containing only the specified tables and their mutual FKs."""
        name_set = {t.lower() for t in table_names}
        pruned_tables = {k: v for k, v in self.tables.items() if k.lower() in name_set}
        pruned_fks = [
            fk for fk in self.foreign_keys
            if fk.from_table.lower() in name_set and fk.to_table.lower() in name_set
        ]
        return DatabaseSchema(
            db_id=f"{self.db_id}_pruned",
            description=self.description,
            tables=pruned_tables,
            foreign_keys=pruned_fks,
        )

    def to_ddl(self, include_fks: bool = True) -> str:
        """Generates concatenated DDL for all tables with foreign key constraints."""
        ddls = [table.to_ddl() for table in self.tables.values()]
        if include_fks and self.foreign_keys:
            fk_lines = ["\n-- Foreign Key Relationships:"]
            for fk in self.foreign_keys:
                fk_lines.append(
                    f"-- ALTER TABLE {fk.from_table} ADD FOREIGN KEY ({fk.from_column}) "
                    f"REFERENCES {fk.to_table}({fk.to_column});"
                )
            ddls.append("\n".join(fk_lines))
        return "\n\n".join(ddls)
