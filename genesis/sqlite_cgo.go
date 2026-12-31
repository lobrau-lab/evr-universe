package genesis

/*
#cgo LDFLAGS: -lsqlite3
#include <sqlite3.h>
#include <stdlib.h>

static int bind_text_transient(sqlite3_stmt *stmt, int idx, const char *val) {
    return sqlite3_bind_text(stmt, idx, val, -1, SQLITE_TRANSIENT);
}
*/
import "C"

import (
	"errors"
	"fmt"
	"sync"
	"unsafe"
)

type sqliteDB struct {
	mu sync.Mutex
	db *C.sqlite3
}

func openSQLiteWAL(path string) (*sqliteDB, error) {
	cPath := C.CString(path)
	defer C.free(unsafe.Pointer(cPath))

	var db *C.sqlite3
	flags := C.SQLITE_OPEN_READWRITE | C.SQLITE_OPEN_CREATE | C.SQLITE_OPEN_FULLMUTEX
	if rc := C.sqlite3_open_v2(cPath, &db, C.int(flags), nil); rc != C.SQLITE_OK {
		msg := "sqlite3_open_v2 failed"
		if db != nil {
			msg = C.GoString(C.sqlite3_errmsg(db))
			C.sqlite3_close(db)
		}
		return nil, fmt.Errorf("%s (rc=%d)", msg, int(rc))
	}

	s := &sqliteDB{db: db}
	pragmas := []string{
		"PRAGMA journal_mode=WAL;",
		"PRAGMA synchronous=FULL;",
		"PRAGMA foreign_keys=ON;",
		"PRAGMA busy_timeout=5000;",
	}
	for _, p := range pragmas {
		if err := s.execLocked(p); err != nil {
			_ = s.Close()
			return nil, fmt.Errorf("init pragma %q: %w", p, err)
		}
	}
	return s, nil
}

func (s *sqliteDB) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.db == nil {
		return nil
	}
	rc := C.sqlite3_close_v2(s.db)
	s.db = nil
	if rc != C.SQLITE_OK {
		return fmt.Errorf("sqlite3_close_v2 failed (rc=%d)", int(rc))
	}
	return nil
}

func (s *sqliteDB) execLocked(sql string, args ...any) error {
	if s.db == nil {
		return errors.New("sqlite database closed")
	}
	stmt, err := s.prepareLocked(sql, args...)
	if err != nil {
		return err
	}
	defer C.sqlite3_finalize(stmt)

	for {
		rc := C.sqlite3_step(stmt)
		if rc == C.SQLITE_DONE {
			return nil
		}
		if rc == C.SQLITE_ROW {
			continue
		}
		return fmt.Errorf("sqlite step error: %s (rc=%d)", C.GoString(C.sqlite3_errmsg(s.db)), int(rc))
	}
}

func (s *sqliteDB) queryLocked(sql string, args ...any) ([][]any, error) {
	if s.db == nil {
		return nil, errors.New("sqlite database closed")
	}
	stmt, err := s.prepareLocked(sql, args...)
	if err != nil {
		return nil, err
	}
	defer C.sqlite3_finalize(stmt)

	cols := int(C.sqlite3_column_count(stmt))
	var rows [][]any
	for {
		rc := C.sqlite3_step(stmt)
		if rc == C.SQLITE_DONE {
			return rows, nil
		}
		if rc != C.SQLITE_ROW {
			return nil, fmt.Errorf("sqlite query error: %s (rc=%d)", C.GoString(C.sqlite3_errmsg(s.db)), int(rc))
		}
		row := make([]any, cols)
		for i := 0; i < cols; i++ {
			switch C.sqlite3_column_type(stmt, C.int(i)) {
			case C.SQLITE_NULL:
				row[i] = nil
			case C.SQLITE_INTEGER:
				row[i] = int64(C.sqlite3_column_int64(stmt, C.int(i)))
			case C.SQLITE_FLOAT:
				row[i] = float64(C.sqlite3_column_double(stmt, C.int(i)))
			default:
				cText := C.sqlite3_column_text(stmt, C.int(i))
				if cText == nil {
					row[i] = ""
				} else {
					row[i] = C.GoString((*C.char)(unsafe.Pointer(cText)))
				}
			}
		}
		rows = append(rows, row)
	}
}

func (s *sqliteDB) prepareLocked(sql string, args ...any) (*C.sqlite3_stmt, error) {
	cSQL := C.CString(sql)
	defer C.free(unsafe.Pointer(cSQL))

	var stmt *C.sqlite3_stmt
	if rc := C.sqlite3_prepare_v2(s.db, cSQL, -1, &stmt, nil); rc != C.SQLITE_OK {
		return nil, fmt.Errorf("sqlite prepare %q: %s (rc=%d)", sql, C.GoString(C.sqlite3_errmsg(s.db)), int(rc))
	}

	for i, arg := range args {
		idx := C.int(i + 1)
		var rc C.int
		switch v := arg.(type) {
		case nil:
			rc = C.sqlite3_bind_null(stmt, idx)
		case string:
			cStr := C.CString(v)
			rc = C.bind_text_transient(stmt, idx, cStr)
			C.free(unsafe.Pointer(cStr))
		case *string:
			if v == nil {
				rc = C.sqlite3_bind_null(stmt, idx)
			} else {
				cStr := C.CString(*v)
				rc = C.bind_text_transient(stmt, idx, cStr)
				C.free(unsafe.Pointer(cStr))
			}
		case int:
			rc = C.sqlite3_bind_int64(stmt, idx, C.sqlite3_int64(v))
		case int64:
			rc = C.sqlite3_bind_int64(stmt, idx, C.sqlite3_int64(v))
		default:
			C.sqlite3_finalize(stmt)
			return nil, fmt.Errorf("unsupported sqlite arg type %T", arg)
		}
		if rc != C.SQLITE_OK {
			C.sqlite3_finalize(stmt)
			return nil, fmt.Errorf("sqlite bind arg %d: %s (rc=%d)", i+1, C.GoString(C.sqlite3_errmsg(s.db)), int(rc))
		}
	}
	return stmt, nil
}
