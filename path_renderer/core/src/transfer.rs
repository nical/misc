use crate::BindingsId;
use crate::render_pass::PassEncoderContext;
use crate::units::{SurfaceIntPoint, SurfaceIntRect, SurfaceIntSize};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ReadbackError {
    Unknown
}

pub struct ReadbackImage<'l> {
    /// Pixel data, `bytes_per_row` bytes per row.
    pub data: &'l [u8],
    pub size: SurfaceIntSize,
    /// Distance in bytes between the start of two consecutive rows,
    /// including row padding.
    pub stride: u32,
    /// Size in bytes of the pixel data of a row, excluding padding.
    /// TODO: Store the format and derive this instead.
    pub unpadded_bytes_per_row: u32,
    // pub format: ImageFormat,
}

impl<'l> ReadbackImage<'l> {
    /// Iterate over the pixel data of each row, excluding padding.
    pub fn rows(&self) -> impl Iterator<Item = &'l [u8]> + 'l {
        let unpadded = self.unpadded_bytes_per_row as usize;
        self.data
            .chunks(self.stride as usize)
            .take(self.size.height as usize)
            .map(move |row| &row[..unpadded])
    }
}

pub type ImageReadbackCallback = Box<dyn FnOnce(Result<ReadbackImage, ReadbackError>) + Send>;

pub enum Transfer {
    TextureToTexture {
        src: BindingsId,
        dst: BindingsId,
        size: SurfaceIntSize,
        src_offset: SurfaceIntPoint,
        dst_offset: SurfaceIntPoint,
    },
    TextureToBuffer {
        src: BindingsId,
        dst: BindingsId,
        size: SurfaceIntSize,
        src_offset: SurfaceIntPoint,
        dst_offset: u64,
    },
    BufferToTexture {
        src: BindingsId,
        dst: BindingsId,
        size: SurfaceIntSize,
        src_offset: u64,
        dst_offset: SurfaceIntPoint,
    },
    BufferToBuffer {
        src: BindingsId,
        dst: BindingsId,
        size: u64,
        src_offset: u64,
        dst_offset: u64,
    },
    ReadbackTexture {
        src: BindingsId,
        rect: Option<SurfaceIntRect>,
        callback: Option<ImageReadbackCallback>,
    }
}

impl Transfer {
    pub fn run(
        &mut self,
        transfers: &mut Transfers,
        ctx: &mut PassEncoderContext,
        device: &wgpu::Device,
    ) {
        match self {
            Self::ReadbackTexture { src, rect, callback } => {
                let texture = ctx.bindings.resolve_texture(*src).unwrap();
                let format = texture.format();
                let bpp = format.block_copy_size(None).unwrap();

                let texture_size = SurfaceIntSize::new(
                    texture.size().width as i32,
                    texture.size().height as i32,
                );
                let rect = rect.unwrap_or(SurfaceIntRect::from_size(texture_size));
                let size = rect.size();

                let unpadded_bytes_per_row = size.width as u32 * bpp;
                let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
                let bytes_per_row = unpadded_bytes_per_row.div_ceil(align) * align;

                let readback_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("readback buffer"),
                    size: bytes_per_row as u64 * size.height as u64,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });

                ctx.encoder.copy_texture_to_buffer(
                    wgpu::TexelCopyTextureInfo {
                        texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d {
                            x: rect.min.x as u32,
                            y: rect.min.y as u32,
                            z: 0,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyBufferInfo {
                        buffer: &readback_buffer,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(bytes_per_row),
                            rows_per_image: None,
                        },
                    },
                    wgpu::Extent3d {
                        width: size.width as u32,
                        height: size.height as u32,
                        depth_or_array_layers: 1,
                    },
                );

                transfers.pending_readbacks.push(PendingReadback {
                    buffer: readback_buffer,
                    size,
                    bytes_per_row,
                    unpadded_bytes_per_row,
                    format,
                    callback: callback.take(),
                });
            }
            _ => {
                todo!()
            }
        }
    }
}

struct PendingReadback {
    buffer: wgpu::Buffer,
    size: SurfaceIntSize,
    bytes_per_row: u32,
    unpadded_bytes_per_row: u32,
    #[allow(unused)]
    format: wgpu::TextureFormat,
    callback: Option<ImageReadbackCallback>,
}

pub struct Transfers {
    // TODO: move staging buffer pool here.
    // TODO: readback buffer pool.
    pending_readbacks: Vec<PendingReadback>,
}

impl Transfers {
    pub fn new() -> Self {
        Transfers {
            pending_readbacks: Vec::new(),
        }
    }

    pub fn end_frame(&mut self) {
        for readback in &mut self.pending_readbacks {
            if let Some(callback) = readback.callback.take() {
                let size = readback.size;
                let bytes_per_row = readback.bytes_per_row;
                let unpadded_bytes_per_row = readback.unpadded_bytes_per_row;
                let readback_buffer = readback.buffer.clone();
                readback.buffer.map_async(
                    wgpu::MapMode::Read,
                    ..,
                    move |result| {
                        match result {
                            Ok(()) => {
                                let view = readback_buffer.get_mapped_range(..);
                                let image = ReadbackImage {
                                    size,
                                    data: &view[..],
                                    stride: bytes_per_row,
                                    unpadded_bytes_per_row,
                                };
                                callback(Ok(image));
                            }
                            Err(_error) => {
                                callback(Err(ReadbackError::Unknown));
                            }
                        }
                    }
                );
            }
        }
    }
}
