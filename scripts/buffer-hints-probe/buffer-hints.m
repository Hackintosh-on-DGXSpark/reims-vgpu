#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>

// Exit 0 only if every pipeline produces the same expected value.
int main(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) device = MTLCopyAllDevices().firstObject;
        if (!device) { fprintf(stderr, "No Metal device\n"); return 2; }
        fprintf(stderr, "Device: %s\n", device.name.UTF8String);
        NSError *error = nil;
        NSString *source = @"#include <metal_stdlib>\nusing namespace metal;\n"
            @"kernel void add(device const uint &a [[buffer(0)]],"
            @"device uint &out [[buffer(1)]], device const uint &b [[buffer(3)]])"
            @"{ out = a + b; }";
        id<MTLLibrary> library = [device newLibraryWithSource:source options:nil error:&error];
        id<MTLFunction> add = [library newFunctionWithName:@"add"];
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (!add || !queue) { NSLog(@"Setup failed: %@", error); return 2; }

        int failures = 0;
        const char *labels[] = {"default", "immutable slot 0", "immutable slot 3",
                                "both immutable", "mutable slot 0"};
        for (int i = 0; i < 5; ++i) {
            MTLComputePipelineDescriptor *desc = [MTLComputePipelineDescriptor new];
            desc.computeFunction = add;
            desc.label = [NSString stringWithUTF8String:labels[i]];
            if (i == 1 || i == 3) desc.buffers[0].mutability = MTLMutabilityImmutable;
            if (i == 2 || i == 3) desc.buffers[3].mutability = MTLMutabilityImmutable;
            if (i == 4) desc.buffers[0].mutability = MTLMutabilityMutable;
            id<MTLComputePipelineState> pipeline =
                [device newComputePipelineStateWithDescriptor:desc options:0 reflection:nil error:&error];
            if (!pipeline) { NSLog(@"%s pipeline failed: %@", labels[i], error); ++failures; continue; }

            uint32_t a = 4, b = 11, sentinel = UINT32_MAX;
            id<MTLBuffer> output = [device newBufferWithBytes:&sentinel length:sizeof(sentinel)
                                                     options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            if (!output || !cmd || !enc) { fprintf(stderr, "Allocation failed\n"); return 2; }
            [enc setComputePipelineState:pipeline];
            [enc setBytes:&a length:sizeof(a) atIndex:0];
            [enc setBytes:&b length:sizeof(b) atIndex:3];
            [enc setBuffer:output offset:0 atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            uint32_t actual = *(uint32_t *)output.contents;
            BOOL ok = cmd.status == MTLCommandBufferStatusCompleted && actual == 15;
            printf("%s: expected 15, got %u (%s)\n", labels[i], actual, ok ? "PASS" : "FAIL");
            if (!ok) { ++failures; if (cmd.error) NSLog(@"%@", cmd.error); }
        }
        return failures ? 1 : 0;
    }
}
