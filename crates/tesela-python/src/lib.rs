//! Python bindings: `tesela._tesela`.
//!
//! Arrays cross the boundary as flat `uint8` views of C-contiguous NumPy
//! arrays plus their logical shape, so any element type is moved without
//! copies or conversions. Reads and writes release the GIL.

#![allow(unsafe_code)] // PyO3's generated module glue.

use numpy::{PyReadonlyArray1, PyReadwriteArray1};
use pyo3::exceptions::{PyNotImplementedError, PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use tesela::nnunet::{self, ParamLimits};
use tesela::{
    Compressor, DType, Durability, Error, FileSource, FileStreamWriter, MmapSource, Source, SplitMode, WriteOptions,
};

fn err(e: Error) -> PyErr {
    match e {
        Error::Io(io) => PyOSError::new_err(io.to_string()),
        Error::Unsupported(_) => PyNotImplementedError::new_err(e.to_string()),
        other => PyValueError::new_err(other.to_string()),
    }
}

fn compressor(codec: &str) -> PyResult<Compressor> {
    match codec.to_ascii_lowercase().as_str() {
        "lz4" => Ok(Compressor::Lz4),
        "lz4hc" => Ok(Compressor::Lz4hc),
        "zstd" => Ok(Compressor::Zstd),
        other => Err(PyNotImplementedError::new_err(format!("codec {other:?} (Tesela writes lz4, lz4hc and zstd)"))),
    }
}

fn slice_mut<'a>(out: &'a mut PyReadwriteArray1<'_, u8>) -> PyResult<&'a mut [u8]> {
    out.as_slice_mut().map_err(|_| PyValueError::new_err("the output must be C-contiguous"))
}

/// A B2ND array open for reading.
#[pyclass(name = "Array", module = "tesela._tesela", frozen, skip_from_py_object)]
struct PyArray {
    inner: tesela::Array<Box<dyn Source>>,
    path: String,
    mmap: bool,
}

fn open_source(path: &std::path::Path, mmap: bool) -> tesela::Result<Box<dyn Source>> {
    if mmap {
        // SAFETY: the caller asked for a map (`mmap=True`) and so takes on
        // the contract of `MmapSource::open`, as with numpy.memmap or
        // python-blosc2's `mmap_mode="r"`: the file is not truncated or
        // rewritten in place while open. nnU-Net replaces files by renaming.
        #[allow(unsafe_code)]
        let m = unsafe { MmapSource::open(path) }?;
        Ok(Box::new(m))
    } else {
        Ok(Box::new(FileSource::open(path)?))
    }
}

#[pymethods]
impl PyArray {
    /// Opens a `.b2nd` file: reads its header and chunk index. With `mmap`,
    /// the file is mapped and chunks are decoded from the page cache without
    /// a copy; it must then not be truncated or rewritten in place while open.
    #[new]
    #[pyo3(signature = (path, mmap=false))]
    #[allow(clippy::needless_pass_by_value)] // PyO3 extracts arguments by value.
    fn new(py: Python<'_>, path: std::path::PathBuf, mmap: bool) -> PyResult<Self> {
        let inner = py.detach(|| tesela::Array::from_source(open_source(&path, mmap)?)).map_err(err)?;
        Ok(Self { inner, path: path.to_string_lossy().into_owned(), mmap })
    }

    /// The path the array was opened from.
    #[getter]
    fn path(&self) -> &str {
        &self.path
    }

    /// Whether the file is memory-mapped.
    #[getter]
    fn mmap(&self) -> bool {
        self.mmap
    }

    /// The array shape.
    #[getter]
    fn shape(&self) -> Vec<usize> {
        self.inner.shape().to_vec()
    }

    /// The chunk shape.
    #[getter]
    fn chunks(&self) -> Vec<usize> {
        self.inner.chunks().to_vec()
    }

    /// The block shape.
    #[getter]
    fn blocks(&self) -> Vec<usize> {
        self.inner.blocks().to_vec()
    }

    /// The NumPy type string, e.g. `"<f4"`.
    #[getter]
    fn dtype(&self) -> String {
        self.inner.dtype().to_numpy()
    }

    /// Bytes of the frame (the file).
    #[getter]
    fn frame_len(&self) -> u64 {
        self.inner.frame().frame_len
    }

    /// Compressed bytes of the chunks (python-blosc2's `schunk.cbytes`).
    #[getter]
    fn cbytes(&self) -> u64 {
        self.inner.frame().cbytes
    }

    /// Compression parameters recorded in the frame header.
    fn cparams<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let h = self.inner.frame();
        let d = PyDict::new(py);
        d.set_item("codec", h.compcode)?;
        d.set_item("clevel", h.clevel)?;
        d.set_item("filters", h.filters.to_vec())?;
        d.set_item("filters_meta", h.filters_meta.to_vec())?;
        d.set_item("splitmode", h.splitmode)?;
        d.set_item("typesize", h.typesize)?;
        d.set_item("blocksize", h.blocksize)?;
        d.set_item("nthreads", h.nthreads_c)?;
        Ok(d)
    }

    /// Reads `[start, stop)` into the flat byte view `out` of a C-ordered
    /// array of shape `out_shape`, placing `start` at `out_start`. When `pad`
    /// is given, every element outside the box is set to it.
    #[pyo3(signature = (out, start, stop, out_shape, out_start, pad=None, threads=1))]
    #[allow(clippy::too_many_arguments, clippy::needless_pass_by_value)]
    fn read_into(
        &self,
        py: Python<'_>,
        mut out: PyReadwriteArray1<'_, u8>,
        start: Vec<usize>,
        stop: Vec<usize>,
        out_shape: Vec<usize>,
        out_start: Vec<usize>,
        pad: Option<&[u8]>,
        threads: usize,
    ) -> PyResult<()> {
        let dst = slice_mut(&mut out)?;
        let mut pad_buf = [0u8; 256];
        let pad_len = match pad {
            Some(p) if p.len() <= pad_buf.len() => {
                pad_buf[..p.len()].copy_from_slice(p);
                Some(p.len())
            }
            Some(p) => {
                return Err(PyValueError::new_err(format!(
                    "pad value of {} bytes for {}-byte items",
                    p.len(),
                    self.inner.dtype().size()
                )));
            }
            None => None,
        };
        py.detach(|| match pad_len {
            Some(n) => {
                self.inner.read_box_padded_into(&start, &stop, dst, &out_shape, &out_start, &pad_buf[..n], threads)
            }
            None => self.inner.read_box_into(&start, &stop, dst, &out_shape, &out_start, threads),
        })
        .map_err(err)
    }

    /// Decodes every chunk; returns the counts of each kind of chunk.
    #[pyo3(signature = (threads=1))]
    fn verify<'py>(&self, py: Python<'py>, threads: usize) -> PyResult<Bound<'py, PyDict>> {
        let c = py.detach(|| self.inner.verify_with_threads(threads)).map_err(err)?;
        let d = PyDict::new(py);
        d.set_item("compressed", c.compressed)?;
        d.set_item("memcpyed", c.memcpyed)?;
        d.set_item("special", c.special)?;
        Ok(d)
    }
}

/// Streaming, O(1-chunk)-RAM atomic B2ND file writer.
#[pyclass(name = "StreamWriter", module = "tesela._tesela", frozen, skip_from_py_object)]
struct PyStreamWriter {
    inner: std::sync::Mutex<Option<FileStreamWriter>>,
}

#[pymethods]
impl PyStreamWriter {
    #[new]
    #[pyo3(signature = (path, shape, dtype, chunks, blocks, *, codec="lz4hc", clevel=5, filters=vec![1], filters_meta=None, splitmode=3, threads=1, fsync=true, special_values=false))]
    #[allow(clippy::too_many_arguments, clippy::needless_pass_by_value)]
    fn new(
        py: Python<'_>,
        path: std::path::PathBuf,
        shape: Vec<usize>,
        dtype: &str,
        chunks: Vec<usize>,
        blocks: Vec<usize>,
        codec: &str,
        clevel: u8,
        filters: Vec<u8>,
        filters_meta: Option<Vec<u8>>,
        splitmode: u8,
        threads: usize,
        fsync: bool,
        special_values: bool,
    ) -> PyResult<Self> {
        let dtype = DType::from_numpy(dtype).map_err(err)?;
        if filters.len() > 6 || filters_meta.as_ref().is_some_and(|m| m.len() > 6) {
            return Err(PyValueError::new_err("at most 6 filters"));
        }
        let mut f = [0u8; 6];
        f[..filters.len()].copy_from_slice(&filters);
        let mut fm = [0u8; 6];
        if let Some(m) = &filters_meta {
            fm[..m.len()].copy_from_slice(m);
        }
        let opts = WriteOptions {
            chunks,
            blocks,
            compressor: compressor(codec)?,
            clevel,
            filters: f,
            filters_meta: fm,
            split: SplitMode::from_code(splitmode).map_err(err)?,
            threads,
        };
        let durability = if fsync { Durability::Synced } else { Durability::Atomic };
        let w = py
            .detach(|| FileStreamWriter::create(&path, &shape, dtype, &opts, durability))
            .map_err(err)?
            .with_special_values(special_values);
        Ok(Self { inner: std::sync::Mutex::new(Some(w)) })
    }

    #[getter]
    fn nchunks(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .map_or(0, FileStreamWriter::nchunks)
    }

    #[getter]
    fn chunks_written(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .map_or(0, FileStreamWriter::chunks_written)
    }

    #[getter]
    fn next_chunk_shape(&self) -> Option<Vec<usize>> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .and_then(FileStreamWriter::next_chunk_shape)
    }

    fn chunk_box(&self, ci: usize) -> Option<(Vec<usize>, Vec<usize>)> {
        self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner).as_ref().and_then(|w| w.chunk_box(ci))
    }

    #[allow(clippy::needless_pass_by_value)]
    fn write_chunk(&self, py: Python<'_>, data: PyReadonlyArray1<'_, u8>) -> PyResult<()> {
        let bytes = data.as_slice().map_err(|_| PyValueError::new_err("the chunk must be C-contiguous"))?;
        py.detach(|| {
            let mut guard = self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let w = guard.as_mut().ok_or_else(|| Error::Argument("writer is already closed".into()))?;
            w.write_chunk(bytes)
        })
        .map_err(err)
    }

    fn finish<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let stats = py
            .detach(|| {
                let mut guard = self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                let w = guard.take().ok_or_else(|| Error::Argument("writer is already closed".into()))?;
                w.finish()
            })
            .map_err(err)?;
        let d = PyDict::new(py);
        d.set_item("frame_len", stats.frame_len)?;
        d.set_item("cbytes", stats.cbytes)?;
        d.set_item("nbytes", stats.nbytes)?;
        d.set_item("nchunks", stats.nchunks)?;
        d.set_item("zero_chunks", stats.zero_chunks)?;
        Ok(d)
    }

    fn abort(&self) {
        self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take();
    }
}

/// Shape, type string, chunk and block shapes of a `.b2nd` file, from its header alone.
#[pyfunction]
#[allow(clippy::type_complexity, clippy::needless_pass_by_value)] // PyO3 extracts arguments by value.
fn read_meta(py: Python<'_>, path: std::path::PathBuf) -> PyResult<(Vec<u64>, String, Vec<u32>, Vec<u32>)> {
    let (m, dtype) = py.detach(|| tesela::read_meta(&path)).map_err(err)?;
    Ok((m.shape, dtype.to_numpy(), m.chunkshape, m.blockshape))
}

/// Writes the flat byte view `data` of a C-ordered array as a `.b2nd`
/// file, atomically (temporary file, rename), flushed to disk before the
/// rename if `fsync`.
#[pyfunction]
#[pyo3(signature = (path, data, shape, dtype, chunks, blocks, *, codec="lz4hc", clevel=5, filters=vec![1], filters_meta=None, splitmode=3, threads=1, fsync=true, special_values=false))]
#[allow(clippy::too_many_arguments, clippy::needless_pass_by_value)]
fn write<'py>(
    py: Python<'py>,
    path: std::path::PathBuf,
    data: PyReadonlyArray1<'py, u8>,
    shape: Vec<usize>,
    dtype: &str,
    chunks: Vec<usize>,
    blocks: Vec<usize>,
    codec: &str,
    clevel: u8,
    filters: Vec<u8>,
    filters_meta: Option<Vec<u8>>,
    splitmode: u8,
    threads: usize,
    fsync: bool,
    special_values: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let dtype = DType::from_numpy(dtype).map_err(err)?;
    if filters.len() > 6 || filters_meta.as_ref().is_some_and(|m| m.len() > 6) {
        return Err(PyValueError::new_err("at most 6 filters"));
    }
    let mut f = [0u8; 6];
    f[..filters.len()].copy_from_slice(&filters);
    let mut fm = [0u8; 6];
    if let Some(m) = &filters_meta {
        fm[..m.len()].copy_from_slice(m);
    }
    let opts = WriteOptions {
        chunks,
        blocks,
        compressor: compressor(codec)?,
        clevel,
        filters: f,
        filters_meta: fm,
        split: SplitMode::from_code(splitmode).map_err(err)?,
        threads,
    };
    let bytes = data.as_slice().map_err(|_| PyValueError::new_err("the data must be C-contiguous"))?;
    let durability = if fsync { Durability::Synced } else { Durability::Atomic };
    let stats = py
        .detach(|| tesela::write_file_configured(&path, bytes, &shape, dtype, &opts, durability, special_values))
        .map_err(err)?;
    let d = PyDict::new(py);
    d.set_item("frame_len", stats.frame_len)?;
    d.set_item("cbytes", stats.cbytes)?;
    d.set_item("nbytes", stats.nbytes)?;
    d.set_item("nchunks", stats.nchunks)?;
    d.set_item("zero_chunks", stats.zero_chunks)?;
    Ok(d)
}

/// Evaluates standard Blosc2 filter pipelines on a central slab and returns the
/// optimal pipeline and its trial compressed size vs nnU-Net's baseline.
#[pyfunction]
#[pyo3(signature = (data, shape, dtype, blocks, chunks, codec="lz4hc", clevel=5))]
#[allow(clippy::too_many_arguments, clippy::needless_pass_by_value)]
fn select_optimal_filter<'py>(
    py: Python<'py>,
    data: PyReadonlyArray1<'py, u8>,
    shape: Vec<usize>,
    dtype: &str,
    blocks: Vec<usize>,
    chunks: Vec<usize>,
    codec: &str,
    clevel: u8,
) -> PyResult<Bound<'py, PyDict>> {
    let dtype = DType::from_numpy(dtype).map_err(err)?;
    let c = compressor(codec)?;
    let bytes = data.as_slice().map_err(|_| PyValueError::new_err("the data must be C-contiguous"))?;
    let opt =
        py.detach(|| nnunet::select_optimal_filter(bytes, &shape, dtype, &blocks, &chunks, c, clevel)).map_err(err)?;
    let d = PyDict::new(py);
    d.set_item("filters", opt.filters.to_vec())?;
    d.set_item("filters_meta", opt.filters_meta.to_vec())?;
    d.set_item("trial_cbytes", opt.trial_cbytes)?;
    d.set_item("baseline_cbytes", opt.baseline_cbytes)?;
    d.set_item("nnunet_filter", opt.nnunet_filter)?;
    Ok(d)
}

/// nnU-Net's filter choice for an array (0: none, 1: shuffle).
#[pyfunction]
#[pyo3(signature = (data, shape, dtype, blocks, chunks, codec="lz4hc", clevel=5))]
#[allow(clippy::too_many_arguments, clippy::needless_pass_by_value)]
fn select_filter(
    py: Python<'_>,
    data: PyReadonlyArray1<'_, u8>,
    shape: Vec<usize>,
    dtype: &str,
    blocks: Vec<usize>,
    chunks: Vec<usize>,
    codec: &str,
    clevel: u8,
) -> PyResult<u8> {
    let dtype = DType::from_numpy(dtype).map_err(err)?;
    let c = compressor(codec)?;
    let bytes = data.as_slice().map_err(|_| PyValueError::new_err("the data must be C-contiguous"))?;
    py.detach(|| nnunet::select_filter(bytes, &shape, dtype, &blocks, &chunks, c, clevel)).map_err(err)
}

/// nnU-Net's block and chunk shapes for a case; returns `(blocks, chunks)`.
#[pyfunction]
#[pyo3(signature = (image_size, patch_size, bytes_per_pixel=4, max_block_nbytes=131072, max_chunk_nbytes=1572864, max_chunk_to_patch_ratio_per_axis=Some(1.5), grow_singleton_patch_axes=false))]
#[allow(clippy::type_complexity, clippy::needless_pass_by_value)]
fn comp_blosc2_params(
    image_size: [u64; 4],
    patch_size: Vec<u64>,
    bytes_per_pixel: u64,
    max_block_nbytes: u64,
    max_chunk_nbytes: u64,
    max_chunk_to_patch_ratio_per_axis: Option<f64>,
    grow_singleton_patch_axes: bool,
) -> PyResult<([u64; 4], [u64; 4])> {
    let limits = ParamLimits {
        bytes_per_pixel,
        max_block_nbytes,
        max_chunk_nbytes,
        max_chunk_to_patch_ratio_per_axis,
        grow_singleton_patch_axes,
    };
    nnunet::comp_blosc2_params(image_size, &patch_size, &limits).map_err(err)
}

#[pymodule]
fn _tesela(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyArray>()?;
    m.add_class::<PyStreamWriter>()?;
    m.add_function(wrap_pyfunction!(read_meta, m)?)?;
    m.add_function(wrap_pyfunction!(write, m)?)?;
    m.add_function(wrap_pyfunction!(select_filter, m)?)?;
    m.add_function(wrap_pyfunction!(select_optimal_filter, m)?)?;
    m.add_function(wrap_pyfunction!(comp_blosc2_params, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
