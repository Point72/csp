#include <csp/engine/CspType.h>
#include <csp/engine/Struct.h>
#include <gtest/gtest.h>

using namespace csp;

TEST( StructTest, test_struct_releases_meta )
{
    StructMeta::Fields fields = { std::make_shared<Int64StructField>( "value", false ) };
    auto meta = std::make_shared<StructMeta>( "Test", fields, false );
    auto baseline = meta.use_count();

    {
        StructPtr s = meta -> create();
        StructPtr copy = s -> copy();
        StructPtr deepcopy = s -> deepcopy();
        ASSERT_EQ( meta.use_count(), baseline + 3 );
    }

    ASSERT_EQ( meta.use_count(), baseline );
}
