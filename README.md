# fcpy

## Quick start

```bash
make install
make test
make docs
```

Use `make help` to see all available targets.

## Make commands

Use `make <target>` to run common project tasks.

- `make install`  
	Install project dependencies and package setup.

- `make format`  
	Format code.
	- All code: `make format`
	- Specific paths: `make format args='src tests/test_cfl/test_asset_options.py'`

- `make lint`  
	Run linting checks.
	- All code: `make lint`
	- Specific paths: `make lint args='src tests/test_prb'`

- `make test`  
	Run tests.
	- All tests: `make test`
	- Specific targets: `make test args='tests/test_cfl/test_asset_options.py -q'`

- `make docs`  
	Generate API docs.
	- Default: `make docs` (HTML docs for both `cfl` and `prb`)
	- HTML only for one package: `make docs args='html cfl'`
	- PDF only for one package: `make docs args='pdf prb'`

- `make deps`  
	Generate dependency graph with `pydeps`.
	- Default target: `make deps` (project-wide `fcpy`)
	- Package-specific: `make deps args='cfl'`
	- Tests: `make deps args='test_cfl'`
	- Custom pydeps args: `make deps args='fcpy --max-bacon=2 --noshow'`

- `make module-pdfs`  
	Generate per-module code PDFs (docstrings stripped) for all modules in both `cfl` and `prb`.
	Output is written under `doc/module_pdfs/`.

- `make help`  
	Print available make targets.

