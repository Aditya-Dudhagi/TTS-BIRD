"""Schema loaders for enterprise JSON metadata and benchmark (Spider/BIRD) formats."""

import json
from pathlib import Path
from typing import Any, Dict, List, Union

from confidence_pruner.schema.models import (
    ColumnMetadata,
    DatabaseSchema,
    ForeignKeyRelation,
    TableMetadata,
)


class SchemaLoader:
    """Loads database metadata into unified DatabaseSchema format."""

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> DatabaseSchema:
        """Loads from dictionary (either rich enterprise format or Spider format)."""
        if "table_names_original" in data and "column_names_original" in data:
            return cls._from_spider_dict(data)
        return cls._from_enterprise_dict(data)

    @classmethod
    def from_json_file(cls, path: Union[str, Path]) -> DatabaseSchema:
        """Loads schema from JSON file."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list) and len(data) > 0:
            data = data[0]
        return cls.from_dict(data)

    @classmethod
    def _from_enterprise_dict(cls, data: Dict[str, Any]) -> DatabaseSchema:
        """Parses rich enterprise schema format."""
        db_id = data.get("db_id", "enterprise_db")
        description = data.get("description", "")
        
        tables = {}
        for t_name, t_data in data.get("tables", {}).items():
            cols = []
            for c_data in t_data.get("columns", []):
                cols.append(ColumnMetadata(**c_data))
            tables[t_name] = TableMetadata(
                name=t_name,
                description=t_data.get("description"),
                columns=cols,
            )

        fks = []
        for fk_data in data.get("foreign_keys", []):
            fks.append(ForeignKeyRelation(**fk_data))

        return DatabaseSchema(
            db_id=db_id,
            description=description,
            tables=tables,
            foreign_keys=fks,
        )

    @classmethod
    def _from_spider_dict(cls, data: Dict[str, Any]) -> DatabaseSchema:
        """Parses Spider/BIRD benchmark schema metadata."""
        db_id = data.get("db_id", "benchmark_db")
        table_names = data.get("table_names_original", data.get("table_names", []))
        col_names = data.get("column_names_original", data.get("column_names", []))
        col_types = data.get("column_types", [])
        raw_pks = data.get("primary_keys", [])
        primary_keys = set()
        for pk in raw_pks:
            if isinstance(pk, (list, tuple)):
                primary_keys.update(pk)
            elif isinstance(pk, int):
                primary_keys.add(pk)
        raw_fks = data.get("foreign_keys", [])

        # col_names is [[table_idx, col_name], ...]
        tables_cols: Dict[str, List[ColumnMetadata]] = {t: [] for t in table_names}
        col_index_to_table_col: Dict[int, tuple[str, str]] = {}

        for idx, (t_idx, col_name) in enumerate(col_names):
            if t_idx < 0:
                continue  # '*' wildcard
            t_name = table_names[t_idx]
            c_type = col_types[idx] if idx < len(col_types) else "text"
            is_pk = idx in primary_keys
            col_meta = ColumnMetadata(
                name=col_name,
                data_type=c_type.upper(),
                is_primary_key=is_pk,
            )
            tables_cols[t_name].append(col_meta)
            col_index_to_table_col[idx] = (t_name, col_name)

        fks = []
        for fk in raw_fks:
            from_idx, to_idx = fk[0], fk[1]
            if from_idx in col_index_to_table_col and to_idx in col_index_to_table_col:
                from_t, from_c = col_index_to_table_col[from_idx]
                to_t, to_c = col_index_to_table_col[to_idx]
                fks.append(
                    ForeignKeyRelation(
                        from_table=from_t,
                        from_column=from_c,
                        to_table=to_t,
                        to_column=to_c,
                    )
                )

        tables = {
            t_name: TableMetadata(name=t_name, columns=tables_cols[t_name])
            for t_name in table_names
        }

        return DatabaseSchema(db_id=db_id, tables=tables, foreign_keys=fks)
